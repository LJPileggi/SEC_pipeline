import os
import sys
import argparse
import huggingface_hub
import transformers
import msclap

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)


def universal_path_redirect(*args, **kwargs):
    weights_path = os.getenv("LOCAL_CLAP_WEIGHTS_PATH")
    text_path = os.getenv("CLAP_TEXT_ENCODER_PATH")

    if any(x for x in args if "msclap" in str(x)) or "CLAP_weights" in str(kwargs):
        return weights_path

    filename = kwargs.get("filename") or (args[1] if len(args) > 1 else None)
    if filename and text_path:
        return os.path.join(text_path, str(filename))

    return text_path


huggingface_hub.hf_hub_download = universal_path_redirect
transformers.utils.hub.cached_file = universal_path_redirect
transformers.utils.hub.hf_hub_download = universal_path_redirect
msclap.CLAPWrapper.hf_hub_download = universal_path_redirect

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import silhouette_samples

from src.utils import get_config_from_yaml
from src.models import (
    CLAP_initializer,
    spectrogram_n_octaveband_generator_gpu,
    spectrogram_to_audio_batch,
    extract_clap_embedding_from_reconstructed_mel,
)
from src.filterbank_diffusion.data.dataset import DistributedAudioRAWDataset, SEGMENT_DURATION
from src.filterbank_vae.pipeline.spectral import OnlineSpectrogramPipeline
from src.filterbank_vae.models.vae import MelVQVAE, OctaveVQVAE
from src.filterbank_refiner.models.unet_refiner import MelRefinerUNet

# Vincoli sperimentali fissi (cut_secs rigorosamente intero = 7)
FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50

DEFAULT_LATENT_DIM = 256
DEFAULT_NUM_EMBEDDINGS = 1024
DEFAULT_NUM_QUANTIZERS = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage-by-Stage Inter-Class Separability Audit (cut_secs=7, 50 samples/class)"
    )
    parser.add_argument("--vae_checkpoint", type=str, default=os.environ.get("LOCAL_VAE_CHECKPOINT", ""))
    parser.add_argument("--refiner_checkpoint", type=str, default=os.environ.get("LOCAL_REFINER_CHECKPOINT", ""))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS, help="Segment duration in integer seconds (default: 7)")
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS, help="Test samples per class (default: 50)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--fractions",
        type=int,
        nargs="+",
        default=[1, 3, 6, 12, 16, 24, 32],
        help="Fractional-octave denominators to evaluate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "01_stage_separability"),
    )
    return parser.parse_args()


def resolve_checkpoint(explicit_path, env_var, fallback_dir, prefix):
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    env_p = os.environ.get(env_var, "")
    if env_p and os.path.exists(env_p):
        return env_p
    if os.path.exists(fallback_dir):
        pts = [f for f in os.listdir(fallback_dir) if f.startswith(prefix) and f.endswith(".pt")]
        if pts:
            pts.sort(key=lambda x: int(x.replace(prefix, "").replace(".pt", "")))
            return os.path.join(fallback_dir, pts[-1])
    raise FileNotFoundError(f"Checkpoint not found for prefix '{prefix}' (checked: {explicit_path}, {fallback_dir})")


def pool_feature_map(tensor):
    """
    Aggrega una mappa spazio-temporale [B, C, H, W] in un descrittore per-clip [B, C * 2]
    combinando media e deviazione standard temporale dopo media frequenziale.
    """
    freq_mean = tensor.mean(dim=2)
    t_mean = freq_mean.mean(dim=-1)
    t_std = freq_mean.std(dim=-1)
    pooled = torch.cat([t_mean, t_std], dim=-1)
    return F.normalize(pooled.float(), p=2, dim=-1)


def compute_stage_geometry(X_norm, y_true, classes):
    """
    Calcola metriche geometriche e non-parametriche di separabilità inter-classe su X_norm [N, D] (L2-normalizzato).
    """
    num_classes = len(classes)

    sim_mat = np.clip(X_norm @ X_norm.T, -1.0, 1.0)
    dist_mat = 1.0 - sim_mat

    # 1. Semantic Silhouette (usando y_true come partizione)
    sil_samples = silhouette_samples(dist_mat, y_true, metric="precomputed")
    sil_global = float(np.mean(sil_samples))

    # 2. Fisher Discriminant Ratio (FDR)
    global_mean = np.mean(X_norm, axis=0, keepdims=True)
    sb = 0.0
    sw = 0.0
    for c_idx in range(num_classes):
        mask = (y_true == c_idx)
        n_c = np.sum(mask)
        if n_c == 0:
            continue
        X_c = X_norm[mask]
        mean_c = np.mean(X_c, axis=0, keepdims=True)
        sb += n_c * float(np.sum((mean_c - global_mean) ** 2))
        sw += float(np.sum((X_c - mean_c) ** 2))
    fdr = sb / (sw + 1e-12)

    # 3. Leave-One-Out 1-NN
    dist_no_self = dist_mat.copy()
    np.fill_diagonal(dist_no_self, np.inf)
    nn_idx = np.argmin(dist_no_self, axis=1)
    nn_preds = y_true[nn_idx]
    knn_acc = float(np.mean(nn_preds == y_true)) * 100.0

    knn_conf_mat = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, nn_preds):
        knn_conf_mat[t, p] += 1.0
    row_sums = knn_conf_mat.sum(axis=1, keepdims=True)
    knn_conf_norm = np.divide(knn_conf_mat, row_sums, out=np.zeros_like(knn_conf_mat), where=row_sums > 0)

    # 4. Distanze coseno intra-classe vs inter-classe
    class_dist_mat = np.zeros((num_classes, num_classes), dtype=np.float64)
    intra_dists = []
    inter_dists = []
    per_class_records = []

    for i in range(num_classes):
        mask_i = (y_true == i)
        if np.sum(mask_i) == 0:
            continue
        d_ii = dist_mat[np.ix_(mask_i, mask_i)]
        if d_ii.shape[0] > 1:
            triu_vals = d_ii[np.triu_indices(d_ii.shape[0], k=1)]
            mean_intra_i = float(np.mean(triu_vals))
        else:
            mean_intra_i = 0.0
        class_dist_mat[i, i] = mean_intra_i
        intra_dists.append(mean_intra_i)

        inter_i_list = []
        for j in range(num_classes):
            if i == j:
                continue
            mask_j = (y_true == j)
            if np.sum(mask_j) == 0:
                continue
            d_ij = dist_mat[np.ix_(mask_i, mask_j)]
            mean_ij = float(np.mean(d_ij))
            class_dist_mat[i, j] = mean_ij
            inter_dists.append(mean_ij)
            inter_i_list.append(mean_ij)

        mean_inter_i = float(np.mean(inter_i_list)) if inter_i_list else 0.0
        per_class_records.append({
            "class": classes[i],
            "semantic_silhouette": float(np.mean(sil_samples[mask_i])),
            "knn_1_acc_pct": float(knn_conf_norm[i, i] * 100.0),
            "intra_cosine_dist": mean_intra_i,
            "inter_cosine_dist": mean_inter_i,
            "cosine_margin": mean_inter_i - mean_intra_i,
        })

    global_metrics = {
        "semantic_silhouette": sil_global,
        "fisher_discriminant_ratio": float(fdr),
        "knn_1_acc_pct": knn_acc,
        "mean_intra_cosine_dist": float(np.mean(intra_dists)),
        "mean_inter_cosine_dist": float(np.mean(inter_dists)),
        "cosine_margin": float(np.mean(inter_dists) - np.mean(intra_dists)),
    }

    return global_metrics, pd.DataFrame(per_class_records), knn_conf_norm, class_dist_mat


def main():
    args = parse_args()
    cut_secs = int(args.cut_secs)
    assert int(SEGMENT_DURATION) == cut_secs, (
        f"SEGMENT_DURATION ({int(SEGMENT_DURATION)}s) deve coincidere con cut_secs={cut_secs}."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    classes_list, _, _, _, sampling_rate, ref, _, seed, center_freqs, _, _ = get_config_from_yaml("config0.yaml")
    classes_sorted = sorted(classes_list)

    # 1. Risoluzione e caricamento modelli congelati
    vae_ckpt_path = resolve_checkpoint(
        args.vae_checkpoint,
        "LOCAL_VAE_CHECKPOINT",
        os.path.join(src_root, ".models", "vae_model"),
        "dual_vae_epoch_",
    )
    ref_ckpt_path = resolve_checkpoint(
        args.refiner_checkpoint,
        "LOCAL_REFINER_CHECKPOINT",
        os.path.join(src_root, ".models", "refiner_model"),
        "refiner_epoch_",
    )

    ckpt_vae = torch.load(vae_ckpt_path, map_location=device)
    l_dim = int(ckpt_vae.get("latent_dim", DEFAULT_LATENT_DIM))
    n_emb = int(ckpt_vae.get("num_embeddings", DEFAULT_NUM_EMBEDDINGS))
    n_q = int(ckpt_vae.get("num_quantizers", DEFAULT_NUM_QUANTIZERS))
    c_cost = float(ckpt_vae.get("commitment_cost", 0.25))

    mel_vae = MelVQVAE(
        base_channels=64,
        latent_dim=l_dim,
        num_embeddings=n_emb,
        num_quantizers=n_q,
        commitment_cost=c_cost,
    ).to(device)
    octave_vae = OctaveVQVAE(
        base_channels=64,
        latent_dim=l_dim,
        num_embeddings=n_emb,
        num_quantizers=n_q,
        commitment_cost=c_cost,
        shared_quantizer=mel_vae.quantizer,
    ).to(device)

    mel_vae.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_vae["mel_vae_state_dict"].items()})
    octave_vae.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_vae["octave_vae_state_dict"].items()})
    mel_vae.eval()
    octave_vae.eval()

    refiner = MelRefinerUNet(in_channels=1, out_channels=1, base_channels=32).to(device)
    ckpt_ref = torch.load(ref_ckpt_path, map_location=device)
    refiner.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_ref["refiner_state_dict"].items()})
    refiner.eval()

    weights_path = os.environ.get("LOCAL_CLAP_WEIGHTS_PATH", ".clap_weights/CLAP_weights_2023.pth")
    spectral_pipeline = OnlineSpectrogramPipeline(
        weights_path=weights_path, sample_rate=sampling_rate, device=device
    ).to(device)
    clap_model, _, _ = CLAP_initializer(device=device, use_cuda=(device.type == "cuda"))
    clap_model.clap.to(device)
    clap_model.clap.eval()

    raw_dataset_root = os.path.join(os.environ.get("BASEDIR", "/tmp"), "dataSEC", "RAW_DATASET", "raw_wav")
    test_dataset = DistributedAudioRAWDataset(
        base_dir=raw_dataset_root, split="test", target_samples_per_class=args.samples_per_class
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    stage_names = [
        "0_octave_input",
        "1a_latent_zq_octave",
        "1b_latent_zq_mel_oracle",
        "2a_mel_cross_raw",
        "2b_mel_refined",
        "2c_mel_oracle",
        "3a_clap_resynthesis_naive",
        "3b_clap_cross_raw",
        "3c_clap_refined",
        "3d_clap_oracle",
    ]

    all_global_rows = []
    all_class_rows = []
    pairwise_shift_rows = []

    for fraction in args.fractions:
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"\n[AUDIT] Extracting multi-stage representations for 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )
        stage_buffers = {s: [] for s in stage_names}
        labels_buffer = []

        with torch.inference_mode():
            for raw_audio, class_labels in test_dataloader:
                raw_audio = raw_audio.to(device, non_blocking=True)
                labels_buffer.append(class_labels.numpy())

                x_mel_oracle, x_oct_pchip = spectral_pipeline(
                    raw_audio, format_id=1, fraction_id=fraction, device=device
                )

                specs_gpu = spectrogram_n_octaveband_generator_gpu(
                    raw_audio.float(), sampling_rate, fraction, center_freqs=center_freqs, ref=ref, device=device
                )

                # Encoding & Quantization
                z_e_mel = mel_vae.encoder(x_mel_oracle)
                z_q_mel, _, _ = mel_vae.quantizer(z_e_mel, update_ema=False)

                z_e_oct = octave_vae.encoder(x_oct_pchip)
                z_q_oct, _, _ = octave_vae.quantizer(z_e_oct, update_ema=False)

                # Decoding & 1-Step Refinement
                x_mel_cross_raw = mel_vae.decoder(z_q_oct)
                x_mel_refined = refiner(x_mel_cross_raw)

                # CLAP Embeddings (1024-D L2-normalised)
                resampled_naive = spectrogram_to_audio_batch(specs_gpu, sampling_rate)
                out_naive = clap_model.clap.audio_encoder(resampled_naive)
                emb_naive = out_naive[0] if isinstance(out_naive, (tuple, list)) else out_naive
                if emb_naive.dim() > 2:
                    emb_naive = emb_naive.squeeze(1)

                emb_cross_raw = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_cross_raw, clap_model=clap_model, target_time=1140, device=device
                )
                emb_refined = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_refined, clap_model=clap_model, target_time=1140, device=device
                )
                emb_oracle = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_oracle, clap_model=clap_model, target_time=1140, device=device
                )

                stage_buffers["0_octave_input"].append(pool_feature_map(x_oct_pchip).cpu().numpy())
                stage_buffers["1a_latent_zq_octave"].append(pool_feature_map(z_q_oct).cpu().numpy())
                stage_buffers["1b_latent_zq_mel_oracle"].append(pool_feature_map(z_q_mel).cpu().numpy())
                stage_buffers["2a_mel_cross_raw"].append(pool_feature_map(x_mel_cross_raw).cpu().numpy())
                stage_buffers["2b_mel_refined"].append(pool_feature_map(x_mel_refined).cpu().numpy())
                stage_buffers["2c_mel_oracle"].append(pool_feature_map(x_mel_oracle).cpu().numpy())

                stage_buffers["3a_clap_resynthesis_naive"].append(F.normalize(emb_naive.float(), p=2, dim=-1).cpu().numpy())
                stage_buffers["3b_clap_cross_raw"].append(F.normalize(emb_cross_raw.float(), p=2, dim=-1).cpu().numpy())
                stage_buffers["3c_clap_refined"].append(F.normalize(emb_refined.float(), p=2, dim=-1).cpu().numpy())
                stage_buffers["3d_clap_oracle"].append(F.normalize(emb_oracle.float(), p=2, dim=-1).cpu().numpy())

        y_true = np.concatenate(labels_buffer, axis=0)
        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        stage_conf_mats = {}
        for stg in stage_names:
            X_stg = np.concatenate(stage_buffers[stg], axis=0)
            g_met, df_cls, knn_conf, class_dist = compute_stage_geometry(X_stg, y_true, classes_sorted)

            g_met["cut_secs"] = cut_secs
            g_met["samples_per_class"] = args.samples_per_class
            g_met["octave_fraction"] = fraction
            g_met["stage"] = stg
            all_global_rows.append(g_met)

            df_cls["cut_secs"] = cut_secs
            df_cls["octave_fraction"] = fraction
            df_cls["stage"] = stg
            all_class_rows.append(df_cls)

            stage_conf_mats[stg] = knn_conf

            pd.DataFrame(knn_conf, index=classes_sorted, columns=classes_sorted).to_csv(
                os.path.join(frac_dir, f"knn_confusion_{stg}.csv")
            )
            pd.DataFrame(class_dist, index=classes_sorted, columns=classes_sorted).to_csv(
                os.path.join(frac_dir, f"cosine_distance_{stg}.csv")
            )

        num_c = len(classes_sorted)
        for i in range(num_c):
            for j in range(num_c):
                if i == j:
                    continue
                c_oct = stage_conf_mats["0_octave_input"][i, j]
                c_lat = stage_conf_mats["1a_latent_zq_octave"][i, j]
                c_raw = stage_conf_mats["2a_mel_cross_raw"][i, j]
                c_ref = stage_conf_mats["2b_mel_refined"][i, j]
                c_clap_ref = stage_conf_mats["3c_clap_refined"][i, j]
                c_clap_ora = stage_conf_mats["3d_clap_oracle"][i, j]

                pairwise_shift_rows.append({
                    "cut_secs": cut_secs,
                    "octave_fraction": fraction,
                    "true_class": classes_sorted[i],
                    "confused_with": classes_sorted[j],
                    "knn_conf_0_octave": c_oct,
                    "knn_conf_1a_latent_oct": c_lat,
                    "knn_conf_2a_mel_raw": c_raw,
                    "knn_conf_2b_mel_refined": c_ref,
                    "knn_conf_3c_clap_refined": c_clap_ref,
                    "knn_conf_3d_clap_oracle": c_clap_ora,
                    "delta_latent_vs_octave": c_lat - c_oct,
                    "delta_refiner_vs_raw": c_ref - c_raw,
                    "excess_conf_vs_oracle": c_clap_ref - c_clap_ora,
                })

    pd.DataFrame(all_global_rows).to_csv(os.path.join(args.output_dir, "stage_separability_global.csv"), index=False)
    pd.DataFrame(all_class_rows).to_csv(os.path.join(args.output_dir, "stage_separability_per_class.csv"), index=False)
    pd.DataFrame(pairwise_shift_rows).to_csv(os.path.join(args.output_dir, "pairwise_confusion_trajectory.csv"), index=False)

    print("\n======================================================================================")
    print(f"STAGE-BY-STAGE SEPARABILITY AUDIT COMPLETED (cut_secs={cut_secs}, N={args.samples_per_class}/class)")
    print(f"Results exported to: {args.output_dir}")
    print("======================================================================================\n", flush=True)

    test_dataset.close()


if __name__ == "__main__":
    main()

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_config_from_yaml
from src.models import (
    CLAP_initializer,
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
        description="Failure Modes Analysis & Diagnostic Spectrograms (cut_secs=7, 50 samples/class)"
    )
    parser.add_argument("--vae_checkpoint", type=str, default=os.environ.get("LOCAL_VAE_CHECKPOINT", ""))
    parser.add_argument("--refiner_checkpoint", type=str, default=os.environ.get("LOCAL_REFINER_CHECKPOINT", ""))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS, help="Segment duration in integer seconds (default: 7)")
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS, help="Test samples per class (default: 50)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--top_k_pairs", type=int, default=4, help="Number of worst confusion pairs to plot per fraction")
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
        default=os.path.join(src_root, "results", "validation", "03_failure_modes"),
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


def compute_1nn_confusion(X_norm, y_true, num_classes):
    sim_mat = np.clip(X_norm @ X_norm.T, -1.0, 1.0)
    dist_mat = 1.0 - sim_mat
    np.fill_diagonal(dist_mat, np.inf)
    nn_idx = np.argmin(dist_mat, axis=1)
    nn_preds = y_true[nn_idx]

    conf_mat = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, nn_preds):
        conf_mat[t, p] += 1.0
    row_sums = conf_mat.sum(axis=1, keepdims=True)
    conf_norm = np.divide(conf_mat, row_sums, out=np.zeros_like(conf_mat), where=row_sums > 0)
    return conf_norm, nn_preds


def sanitize_name(name):
    return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")


def plot_failure_panel(x_oct, x_cross, x_ref, x_ora, meta_info, out_path):
    abs_err = np.abs(x_ora - x_ref)
    vmin_mel = float(min(x_ora.min(), x_ref.min(), x_cross.min()))
    vmax_mel = float(max(x_ora.max(), x_ref.max(), x_cross.max()))

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    panels = [
        (x_oct, f"Octave Input (1/{meta_info['fraction']})", "magma", None, None),
        (x_cross, "Mel Cross Raw (VAE)", "viridis", vmin_mel, vmax_mel),
        (x_ref, "Mel Refined (VAE+Ref)", "viridis", vmin_mel, vmax_mel),
        (x_ora, "Mel Oracle (Pristine)", "viridis", vmin_mel, vmax_mel),
        (abs_err, f"|Oracle - Refined|\nMAE={meta_info['mae_ref']:.3f}", "inferno", 0.0, None),
    ]

    for ax, (img, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(img, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Freq bins")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Failure Case #{meta_info['rank']}: True='{meta_info['true_class']}' "
        f"-> Confused='{meta_info['confused_with']}' | "
        f"1/{meta_info['fraction']}-oct | cut_secs={FIXED_CUT_SECS} | "
        f"Latent L2={meta_info['latent_l2']:.3f} | Token Acc={meta_info['tok_acc']:.1f}%",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    cut_secs = int(args.cut_secs)
    assert int(SEGMENT_DURATION) == cut_secs, (
        f"SEGMENT_DURATION ({int(SEGMENT_DURATION)}s) deve coincidere con cut_secs={cut_secs}."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    classes_list, _, _, _, sampling_rate, _, _, seed, _, _, _ = get_config_from_yaml("config0.yaml")
    classes_sorted = sorted(classes_list)
    num_classes = len(classes_sorted)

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

    all_top_pairs = []
    all_sample_details = []

    for fraction in args.fractions:
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"\n[FAILURE MODES] Scanning 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )

        emb_ref_buf, emb_ora_buf, labels_buf = [], [], []
        latent_l2_buf, tok_acc_buf, mae_ref_buf = [], [], []
        oct_specs_cpu, cross_specs_cpu, ref_specs_cpu, ora_specs_cpu = [], [], [], []

        with torch.inference_mode():
            for raw_audio, class_labels in test_dataloader:
                raw_audio = raw_audio.to(device, non_blocking=True)
                labels_buf.append(class_labels.numpy())

                x_mel_oracle, x_oct_pchip = spectral_pipeline(
                    raw_audio, format_id=1, fraction_id=fraction, device=device
                )

                z_e_mel = mel_vae.encoder(x_mel_oracle)
                z_q_mel, _, idx_mel = mel_vae.quantizer(z_e_mel, update_ema=False)

                z_e_oct = octave_vae.encoder(x_oct_pchip)
                z_q_oct, _, idx_oct = octave_vae.quantizer(z_e_oct, update_ema=False)

                x_mel_cross_raw = mel_vae.decoder(z_q_oct)
                x_mel_refined = refiner(x_mel_cross_raw)

                emb_refined = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_refined, clap_model=clap_model, target_time=1140, device=device
                )
                emb_oracle = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_oracle, clap_model=clap_model, target_time=1140, device=device
                )

                emb_ref_buf.append(F.normalize(emb_refined.float(), p=2, dim=-1).cpu().numpy())
                emb_ora_buf.append(F.normalize(emb_oracle.float(), p=2, dim=-1).cpu().numpy())

                l2_per_sample = torch.norm(z_q_mel - z_q_oct, p=2, dim=1).mean(dim=(1, 2)).cpu().numpy()
                tok_acc_per_sample = (idx_mel[:, 0] == idx_oct[:, 0]).float().mean(dim=(1, 2)).cpu().numpy() * 100.0
                mae_per_sample = torch.abs(x_mel_oracle - x_mel_refined).mean(dim=(1, 2, 3)).cpu().numpy()

                latent_l2_buf.append(l2_per_sample)
                tok_acc_buf.append(tok_acc_per_sample)
                mae_ref_buf.append(mae_per_sample)

                oct_specs_cpu.append(x_oct_pchip[:, 0].cpu().numpy().astype(np.float16))
                cross_specs_cpu.append(x_mel_cross_raw[:, 0].cpu().numpy().astype(np.float16))
                ref_specs_cpu.append(x_mel_refined[:, 0].cpu().numpy().astype(np.float16))
                ora_specs_cpu.append(x_mel_oracle[:, 0].cpu().numpy().astype(np.float16))

        y_true = np.concatenate(labels_buf, axis=0)
        X_ref = np.concatenate(emb_ref_buf, axis=0)
        X_ora = np.concatenate(emb_ora_buf, axis=0)
        latent_l2_arr = np.concatenate(latent_l2_buf, axis=0)
        tok_acc_arr = np.concatenate(tok_acc_buf, axis=0)
        mae_ref_arr = np.concatenate(mae_ref_buf, axis=0)

        oct_arr = np.concatenate(oct_specs_cpu, axis=0)
        cross_arr = np.concatenate(cross_specs_cpu, axis=0)
        ref_arr = np.concatenate(ref_specs_cpu, axis=0)
        ora_arr = np.concatenate(ora_specs_cpu, axis=0)

        conf_ref, preds_ref = compute_1nn_confusion(X_ref, y_true, num_classes)
        conf_ora, _ = compute_1nn_confusion(X_ora, y_true, num_classes)

        pair_rows = []
        for i in range(num_classes):
            for j in range(num_classes):
                if i == j:
                    continue
                pair_rows.append({
                    "cut_secs": cut_secs,
                    "octave_fraction": fraction,
                    "true_idx": i,
                    "conf_idx": j,
                    "true_class": classes_sorted[i],
                    "confused_with": classes_sorted[j],
                    "conf_rate_refined": float(conf_ref[i, j]),
                    "conf_rate_oracle": float(conf_ora[i, j]),
                    "excess_conf_vs_oracle": float(conf_ref[i, j] - conf_ora[i, j]),
                })

        df_pairs = pd.DataFrame(pair_rows).sort_values(
            by=["excess_conf_vs_oracle", "conf_rate_refined"], ascending=False
        )
        top_df = df_pairs.head(args.top_k_pairs)
        all_top_pairs.append(df_pairs.head(20))

        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        for rank_idx, (_, row) in enumerate(top_df.iterrows(), start=1):
            t_idx = int(row["true_idx"])
            c_idx = int(row["conf_idx"])
            cand_mask = (y_true == t_idx) & (preds_ref == c_idx)
            cand_indices = np.where(cand_mask)[0]

            if len(cand_indices) == 0:
                continue

            worst_local = cand_indices[int(np.argmax(latent_l2_arr[cand_indices]))]
            meta = {
                "rank": rank_idx,
                "fraction": fraction,
                "true_class": row["true_class"],
                "confused_with": row["confused_with"],
                "sample_idx": int(worst_local),
                "latent_l2": float(latent_l2_arr[worst_local]),
                "tok_acc": float(tok_acc_arr[worst_local]),
                "mae_ref": float(mae_ref_arr[worst_local]),
            }
            all_sample_details.append({**meta, "cut_secs": cut_secs})

            fname = (
                f"failure_{rank_idx}_{sanitize_name(row['true_class'])}"
                f"_vs_{sanitize_name(row['confused_with'])}_1_{fraction}.png"
            )
            plot_failure_panel(
                oct_arr[worst_local].astype(np.float32),
                cross_arr[worst_local].astype(np.float32),
                ref_arr[worst_local].astype(np.float32),
                ora_arr[worst_local].astype(np.float32),
                meta,
                os.path.join(frac_dir, fname),
            )

        print(f"  [OK] Top-{args.top_k_pairs} failure panels saved to: {frac_dir}", flush=True)

    pd.concat(all_top_pairs, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "top_failure_pairs.csv"), index=False
    )
    pd.DataFrame(all_sample_details).to_csv(
        os.path.join(args.output_dir, "failure_samples_detail.csv"), index=False
    )

    print("\n======================================================================================")
    print(f"FAILURE MODES ANALYSIS COMPLETED (cut_secs={cut_secs}, N={args.samples_per_class}/class)")
    print(f"Results exported to: {args.output_dir}")
    print("======================================================================================\n", flush=True)

    test_dataset.close()


if __name__ == "__main__":
    main()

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

from src.utils import get_config_from_yaml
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
        description="Unified Reconstruction Metrics for Dual RVQ-VAE & Refiner (cut_secs=7, 50 samples/class)"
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
        default=os.path.join(src_root, "results", "validation", "00_reconstruction_metrics"),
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


def compute_spectral_metrics_batch(pred, target, eps=1e-8):
    """
    Calcola metriche spettrali per-campione tra pred e target [B, 1, F, T].
    """
    diff = pred - target
    mae = torch.abs(diff).mean(dim=(1, 2, 3))
    mse = (diff ** 2).mean(dim=(1, 2, 3))
    rmse = torch.sqrt(mse + eps)

    # Frobenius norm relativa e assoluta
    frob = torch.norm(diff.flatten(1), p=2, dim=1)
    tgt_norm = torch.norm(target.flatten(1), p=2, dim=1) + eps
    snr = 20.0 * torch.log10(tgt_norm / (frob + eps))

    # Peak Ratio (rapporto tra i picchi spettrali assoluti)
    pred_peak = torch.amax(torch.abs(pred), dim=(1, 2, 3))
    tgt_peak = torch.amax(torch.abs(target), dim=(1, 2, 3)) + eps
    peak_ratio = pred_peak / tgt_peak

    # KL divergence sulle distribuzioni energetiche normalizzate lungo (F, T)
    p_flat = F.softmax(target.flatten(1), dim=1)
    q_log = F.log_softmax(pred.flatten(1), dim=1)
    kl_div = F.kl_div(q_log, p_flat, reduction="none").sum(dim=1)

    return {
        "mae": mae.cpu().numpy(),
        "mse": mse.cpu().numpy(),
        "rmse": rmse.cpu().numpy(),
        "frobenius": frob.cpu().numpy(),
        "snr_db": snr.cpu().numpy(),
        "peak_ratio": peak_ratio.cpu().numpy(),
        "kl_div": kl_div.cpu().numpy(),
    }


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

    node_base = os.environ.get("NODE_TEMP_BASE_DIR", os.path.join(os.environ.get("BASEDIR", "/tmp"), "dataSEC"))
    raw_dataset_root = os.path.join(node_base, "RAW_DATASET", "raw_wav")
    test_dataset = DistributedAudioRAWDataset(
        base_dir=raw_dataset_root, split="test", target_samples_per_class=args.samples_per_class
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    global_rows = []
    class_rows = []

    for fraction in args.fractions:
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"\n[RECON] Computing unified metrics for 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )

        records = []
        with torch.inference_mode():
            for raw_audio, class_labels in test_dataloader:
                raw_audio = raw_audio.to(device, non_blocking=True)
                y_np = class_labels.numpy()

                x_mel_oracle, x_oct_pchip = spectral_pipeline(
                    raw_audio, format_id=1, fraction_id=fraction, device=device
                )

                # Dual RVQ-VAE forward
                z_e_mel = mel_vae.encoder(x_mel_oracle)
                z_q_mel, _, idx_mel = mel_vae.quantizer(z_e_mel, update_ema=False)
                x_mel_auto = mel_vae.decoder(z_q_mel)

                z_e_oct = octave_vae.encoder(x_oct_pchip)
                z_q_oct, _, idx_oct = octave_vae.quantizer(z_e_oct, update_ema=False)
                x_oct_auto = octave_vae.decoder(z_q_oct)

                # Cross-domain + Refiner
                x_mel_cross_raw = mel_vae.decoder(z_q_oct)
                x_mel_refined = refiner(x_mel_cross_raw)

                # Spectral metrics
                m_auto = compute_spectral_metrics_batch(x_mel_auto, x_mel_oracle)
                m_cross = compute_spectral_metrics_batch(x_mel_cross_raw, x_mel_oracle)
                m_ref = compute_spectral_metrics_batch(x_mel_refined, x_mel_oracle)
                m_oct = compute_spectral_metrics_batch(x_oct_auto, x_oct_pchip)

                # Latent alignment metrics
                ze_l2 = torch.norm(z_e_mel - z_e_oct, p=2, dim=1).mean(dim=(1, 2)).cpu().numpy()
                ze_cos = F.cosine_similarity(z_e_mel, z_e_oct, dim=1).mean(dim=(1, 2)).cpu().numpy()
                zq_l2 = torch.norm(z_q_mel - z_q_oct, p=2, dim=1).mean(dim=(1, 2)).cpu().numpy()
                zq_cos = F.cosine_similarity(z_q_mel, z_q_oct, dim=1).mean(dim=(1, 2)).cpu().numpy()

                # RVQ token accuracy per stage
                tok_acc = {}
                for q in range(n_q):
                    tok_acc[f"tok_acc_q{q}_pct"] = (idx_mel[:, q] == idx_oct[:, q]).float().mean(dim=(1, 2)).cpu().numpy() * 100.0

                for b_i in range(len(y_np)):
                    row = {
                        "cut_secs": cut_secs,
                        "octave_fraction": fraction,
                        "class_idx": int(y_np[b_i]),
                        "class": classes_sorted[int(y_np[b_i])],
                        "latent_ze_l2": float(ze_l2[b_i]),
                        "latent_ze_cos": float(ze_cos[b_i]),
                        "latent_zq_l2": float(zq_l2[b_i]),
                        "latent_zq_cos": float(zq_cos[b_i]),
                    }
                    for k, v in m_auto.items():
                        row[f"mel_auto_{k}"] = float(v[b_i])
                    for k, v in m_cross.items():
                        row[f"mel_cross_raw_{k}"] = float(v[b_i])
                    for k, v in m_ref.items():
                        row[f"mel_refined_{k}"] = float(v[b_i])
                    for k, v in m_oct.items():
                        row[f"oct_auto_{k}"] = float(v[b_i])
                    for k, v in tok_acc.items():
                        row[k] = float(v[b_i])
                    records.append(row)

        df_frac = pd.DataFrame(records)
        num_cols = [c for c in df_frac.columns if c not in ["cut_secs", "octave_fraction", "class_idx", "class"]]

        # Aggregazione globale
        g_row = {"cut_secs": cut_secs, "octave_fraction": fraction, "num_samples": len(df_frac)}
        for c in num_cols:
            g_row[f"{c}_mean"] = float(df_frac[c].mean())
            g_row[f"{c}_std"] = float(df_frac[c].std())
        global_rows.append(g_row)

        # Aggregazione per classe
        for c_name, grp in df_frac.groupby("class"):
            c_row = {"cut_secs": cut_secs, "octave_fraction": fraction, "class": c_name, "num_samples": len(grp)}
            for c in num_cols:
                c_row[f"{c}_mean"] = float(grp[c].mean())
            class_rows.append(c_row)

        print(
            f"  [OK] 1/{fraction}-oct | Cross MAE={g_row['mel_cross_raw_mae_mean']:.4f} "
            f"-> Ref MAE={g_row['mel_refined_mae_mean']:.4f} | "
            f"Latent Zq Cos={g_row['latent_zq_cos_mean']:.4f} | "
            f"TokQ0 Acc={g_row['tok_acc_q0_pct_mean']:.1f}%",
            flush=True,
        )

    pd.DataFrame(global_rows).to_csv(os.path.join(args.output_dir, "reconstruction_metrics_global.csv"), index=False)
    pd.DataFrame(class_rows).to_csv(os.path.join(args.output_dir, "reconstruction_metrics_per_class.csv"), index=False)

    print("\n======================================================================================")
    print(f"UNIFIED RECONSTRUCTION METRICS COMPLETED (cut_secs={cut_secs}, N={args.samples_per_class}/class)")
    print(f"Results exported to: {args.output_dir}")
    print("======================================================================================\n", flush=True)

    test_dataset.close()


if __name__ == "__main__":
    main()

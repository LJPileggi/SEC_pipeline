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
from sklearn.manifold import TSNE

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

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
        description="UMAP/t-SNE Visualizations of Latents and CLAP Embeddings per Octave Fraction (cut_secs=7)"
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
        help="Fractional-octave denominators to plot",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["umap", "tsne"],
        choices=["umap", "tsne"],
        help="Dimensionality reduction methods to compute",
    )
    parser.add_argument("--n_neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--min_dist", type=float, default=0.1, help="UMAP min_dist")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "02_umap_tsne"),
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
    Aggrega [B, C, H, W] -> [B, C * 2] normalizzato L2 (media + std temporale dopo media frequenziale).
    """
    freq_mean = tensor.mean(dim=2)
    t_mean = freq_mean.mean(dim=-1)
    t_std = freq_mean.std(dim=-1)
    pooled = torch.cat([t_mean, t_std], dim=-1)
    return F.normalize(pooled.float(), p=2, dim=-1)


def get_class_colors(num_classes):
    cmap = plt.get_cmap("tab20" if num_classes <= 20 else "gist_ncar")
    return [cmap(i / max(1, num_classes - 1)) for i in range(num_classes)]


def project_2d(X, method, seed, args):
    if method == "umap":
        if not HAS_UMAP:
            print("[WARN] umap-learn non installato: salto UMAP.", flush=True)
            return None
        reducer = umap.UMAP(
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            metric="cosine",
            random_state=seed,
        )
        return reducer.fit_transform(X)
    elif method == "tsne":
        perplexity = min(args.perplexity, max(5.0, (X.shape[0] - 1) / 3.0))
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            metric="cosine",
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        return reducer.fit_transform(X)
    return None


def plot_joint_latent(coords_mel, coords_oct, y_true, classes_sorted, fraction, method, out_path):
    colors = get_class_colors(len(classes_sorted))
    fig, ax = plt.subplots(figsize=(12, 9))

    for c_idx, c_name in enumerate(classes_sorted):
        mask = (y_true == c_idx)
        if not np.any(mask):
            continue
        ax.scatter(
            coords_mel[mask, 0],
            coords_mel[mask, 1],
            color=colors[c_idx],
            marker="o",
            s=28,
            alpha=0.75,
            edgecolors="none",
            label=c_name,
        )
        ax.scatter(
            coords_oct[mask, 0],
            coords_oct[mask, 1],
            facecolors="none",
            edgecolors=colors[c_idx],
            marker="^",
            s=36,
            linewidths=0.9,
            alpha=0.85,
        )

    ax.set_title(
        f"Joint Latent Space ({method.upper()}) — 1/{fraction}-Octave | ● Mel Oracle  △ Octave\n"
        f"(cut_secs={FIXED_CUT_SECS}, N={np.sum(y_true == 0)}/class)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    ax.grid(True, linestyle="--", alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.99, 0.5),
        fontsize=8,
        frameon=True,
        title="Classes",
    )
    plt.tight_layout(rect=[0.0, 0.0, 0.84, 1.0])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_clap_grid(coords_dict, y_true, classes_sorted, fraction, method, out_path):
    colors = get_class_colors(len(classes_sorted))
    panels = [
        ("naive", "Resynthesis (Naive Baseline)"),
        ("cross_raw", "Dual RVQ-VAE (Cross Raw)"),
        ("refined", "Dual RVQ-VAE + Refiner"),
        ("oracle", "Oracle (Pristine Mel)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for ax, (key, title) in zip(axes, panels):
        coords = coords_dict[key]
        for c_idx, c_name in enumerate(classes_sorted):
            mask = (y_true == c_idx)
            if not np.any(mask):
                continue
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                color=colors[c_idx],
                s=22,
                alpha=0.8,
                edgecolors="none",
                label=c_name,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, linestyle="--", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.99, 0.5),
        fontsize=8,
        frameon=True,
        title="Classes",
    )
    fig.suptitle(
        f"CLAP Embedding Space Comparison ({method.upper()}) — 1/{fraction}-Octave | cut_secs={FIXED_CUT_SECS}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 0.85, 0.95])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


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

    for fraction in args.fractions:
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"\n[UMAP/TSNE] Extracting features for 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )

        ze_mel_buf, ze_oct_buf = [], []
        clap_naive_buf, clap_cross_buf, clap_ref_buf, clap_ora_buf = [], [], [], []
        labels_buf = []

        with torch.inference_mode():
            for raw_audio, class_labels in test_dataloader:
                raw_audio = raw_audio.to(device, non_blocking=True)
                labels_buf.append(class_labels.numpy())

                x_mel_oracle, x_oct_pchip = spectral_pipeline(
                    raw_audio, format_id=1, fraction_id=fraction, device=device
                )

                specs_gpu = spectrogram_n_octaveband_generator_gpu(
                    raw_audio.float(), sampling_rate, fraction, center_freqs=center_freqs, ref=ref, device=device
                )

                z_e_mel = mel_vae.encoder(x_mel_oracle)
                z_e_oct = octave_vae.encoder(x_oct_pchip)
                z_q_oct, _, _ = octave_vae.quantizer(z_e_oct, update_ema=False)

                x_mel_cross_raw = mel_vae.decoder(z_q_oct)
                x_mel_refined = refiner(x_mel_cross_raw)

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

                ze_mel_buf.append(pool_feature_map(z_e_mel).cpu().numpy())
                ze_oct_buf.append(pool_feature_map(z_e_oct).cpu().numpy())

                clap_naive_buf.append(F.normalize(emb_naive.float(), p=2, dim=-1).cpu().numpy())
                clap_cross_buf.append(F.normalize(emb_cross_raw.float(), p=2, dim=-1).cpu().numpy())
                clap_ref_buf.append(F.normalize(emb_refined.float(), p=2, dim=-1).cpu().numpy())
                clap_ora_buf.append(F.normalize(emb_oracle.float(), p=2, dim=-1).cpu().numpy())

        y_true = np.concatenate(labels_buf, axis=0)
        N = y_true.shape[0]
        class_names_arr = np.array([classes_sorted[i] for i in y_true])

        X_ze_mel = np.concatenate(ze_mel_buf, axis=0)
        X_ze_oct = np.concatenate(ze_oct_buf, axis=0)
        X_ze_joint = np.concatenate([X_ze_mel, X_ze_oct], axis=0)

        clap_spaces = {
            "naive": np.concatenate(clap_naive_buf, axis=0),
            "cross_raw": np.concatenate(clap_cross_buf, axis=0),
            "refined": np.concatenate(clap_ref_buf, axis=0),
            "oracle": np.concatenate(clap_ora_buf, axis=0),
        }

        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        for method in args.methods:
            # 1. Joint Latent Projection
            coords_joint = project_2d(X_ze_joint, method, seed, args)
            if coords_joint is not None:
                c_mel = coords_joint[:N]
                c_oct = coords_joint[N:]

                plot_joint_latent(
                    c_mel,
                    c_oct,
                    y_true,
                    classes_sorted,
                    fraction,
                    method,
                    os.path.join(frac_dir, f"latent_joint_{method}_1_{fraction}.png"),
                )

                df_lat = pd.DataFrame({
                    "class": class_names_arr,
                    "class_idx": y_true,
                    "mel_x": c_mel[:, 0],
                    "mel_y": c_mel[:, 1],
                    "oct_x": c_oct[:, 0],
                    "oct_y": c_oct[:, 1],
                    "cut_secs": cut_secs,
                    "octave_fraction": fraction,
                })
                df_lat.to_csv(os.path.join(frac_dir, f"latent_joint_{method}_1_{fraction}.csv"), index=False)

            # 2. CLAP 4-way Comparison Grid
            coords_dict = {}
            valid = True
            for key, X_clap in clap_spaces.items():
                proj = project_2d(X_clap, method, seed, args)
                if proj is None:
                    valid = False
                    break
                coords_dict[key] = proj

            if valid:
                plot_clap_grid(
                    coords_dict,
                    y_true,
                    classes_sorted,
                    fraction,
                    method,
                    os.path.join(frac_dir, f"clap_comparison_{method}_1_{fraction}.png"),
                )

                rows = {"class": class_names_arr, "class_idx": y_true, "cut_secs": cut_secs, "octave_fraction": fraction}
                for key in ["naive", "cross_raw", "refined", "oracle"]:
                    rows[f"{key}_x"] = coords_dict[key][:, 0]
                    rows[f"{key}_y"] = coords_dict[key][:, 1]
                pd.DataFrame(rows).to_csv(
                    os.path.join(frac_dir, f"clap_comparison_{method}_1_{fraction}.csv"), index=False
                )

        print(f"  [OK] Plots and coordinates saved to: {frac_dir}", flush=True)

    print("\n======================================================================================")
    print(f"UMAP/t-SNE VISUALIZATIONS COMPLETED (cut_secs={cut_secs}, N={args.samples_per_class}/class)")
    print(f"Results exported to: {args.output_dir}")
    print("======================================================================================\n", flush=True)

    test_dataset.close()


if __name__ == "__main__":
    main()

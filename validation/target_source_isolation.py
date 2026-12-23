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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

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
        description="Target-vs-Spurious Acoustic Source Isolation (One-vs-Rest, cut_secs=7, 50 samples/class)"
    )
    parser.add_argument("--vae_checkpoint", type=str, default=os.environ.get("LOCAL_VAE_CHECKPOINT", ""))
    parser.add_argument("--refiner_checkpoint", type=str, default=os.environ.get("LOCAL_REFINER_CHECKPOINT", ""))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS, help="Segment duration in integer seconds (default: 7)")
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS, help="Test samples per class (default: 50)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_splits", type=int, default=5, help="Stratified K-Fold splits for OvR linear probe")
    parser.add_argument(
        "--fractions",
        type=int,
        nargs="+",
        default=[1, 3, 6, 12, 16, 24, 32],
        help="Fractional-octave denominators to evaluate",
    )
    parser.add_argument(
        "--target_classes",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit list of target class names to evaluate as individual OvR scenarios",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "04_target_isolation"),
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


def build_scenarios(classes_sorted, explicit_targets=None):
    """
    Costruisce gli scenari operativi di monitoraggio acustico (One-vs-Rest).
    Se vengono passate classi esplicite da CLI usa quelle; altrimenti raggruppa
    automaticamente per parole chiave (eolico, ferroviario, stradale).
    """
    if explicit_targets:
        return {c: [c] for c in explicit_targets if c in classes_sorted}

    keyword_groups = {
        "wind_turbine": ["wind", "turbine"],
        "railway_train": ["train", "rail"],
        "road_traffic": ["car", "truck", "vehicle", "traffic", "motor", "engine"],
    }

    scenarios = {}
    for scenario_name, keywords in keyword_groups.items():
        matched = [
            c for c in classes_sorted
            if any(kw in c.lower() for kw in keywords)
        ]
        if matched:
            scenarios[scenario_name] = matched

    if not scenarios:
        # Fallback: prime 3 classi alfabetiche se nessuna keyword coincide
        for c in classes_sorted[:3]:
            scenarios[c] = [c]

    return scenarios


def evaluate_ovr_probe(X_norm, y_true, target_indices, classes_sorted, n_splits, seed):
    """
    Valuta un classificatore binario LogisticRegression (class_weight='balanced')
    in Stratified K-Fold CV per isolare target_indices dal resto delle classi spurie.
    """
    y_bin = np.isin(y_true, target_indices).astype(np.int64)
    if np.sum(y_bin) < n_splits or np.sum(1 - y_bin) < n_splits:
        return None, []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_bin), dtype=np.float64)
    oof_preds = np.zeros(len(y_bin), dtype=np.int64)

    for train_idx, val_idx in skf.split(X_norm, y_bin):
        clf = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_norm[train_idx], y_bin[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X_norm[val_idx])[:, 1]
        oof_preds[val_idx] = (oof_probs[val_idx] >= 0.5).astype(np.int64)

    prec = float(precision_score(y_bin, oof_preds, zero_division=0))
    rec = float(recall_score(y_bin, oof_preds, zero_division=0))
    f1 = float(f1_score(y_bin, oof_preds, zero_division=0))
    roc_auc = float(roc_auc_score(y_bin, oof_probs))
    pr_auc = float(average_precision_score(y_bin, oof_probs))

    # FPR = eventi spuri scambiati per target (contaminazione misura)
    # FNR = finestre target valide scartate
    neg_mask = (y_bin == 0)
    pos_mask = (y_bin == 1)
    fpr_pct = float(np.mean(oof_preds[neg_mask] == 1) * 100.0) if np.any(neg_mask) else 0.0
    fnr_pct = float(np.mean(oof_preds[pos_mask] == 0) * 100.0) if np.any(pos_mask) else 0.0

    metrics = {
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "spurious_fpr_pct": fpr_pct,
        "target_fnr_pct": fnr_pct,
    }

    # Identificazione classi spurie con maggior tasso di contaminazione (FP per classe)
    spurious_rows = []
    for c_idx, c_name in enumerate(classes_sorted):
        if c_idx in target_indices:
            continue
        c_mask = (y_true == c_idx)
        if not np.any(c_mask):
            continue
        fp_rate = float(np.mean(oof_preds[c_mask] == 1) * 100.0)
        mean_prob = float(np.mean(oof_probs[c_mask]))
        spurious_rows.append({
            "spurious_class": c_name,
            "fp_contamination_pct": fp_rate,
            "mean_target_prob": mean_prob,
        })
    spurious_rows.sort(key=lambda r: (r["fp_contamination_pct"], r["mean_target_prob"]), reverse=True)

    return metrics, spurious_rows[:5]


def plot_isolation_curves(df_metrics, out_path):
    scenarios = sorted(df_metrics["scenario"].unique())
    backbones = ["naive_resynthesis", "cross_raw", "refined", "oracle"]
    labels_map = {
        "naive_resynthesis": "Resynthesis (Naive)",
        "cross_raw": "Dual RVQ-VAE (Raw)",
        "refined": "Dual RVQ-VAE + Refiner",
        "oracle": "Oracle (Pristine Mel)",
    }
    colors_map = {
        "naive_resynthesis": "#d62728",
        "cross_raw": "#ff7f0e",
        "refined": "#1f77b4",
        "oracle": "#2ca02c",
    }

    fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 5), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]

    for ax, scen in zip(axes, scenarios):
        sub_scen = df_metrics[df_metrics["scenario"] == scen]
        for bb in backbones:
            sub_bb = sub_scen[sub_scen["backbone"] == bb].sort_values("octave_fraction")
            if sub_bb.empty:
                continue
            x_labels = [f"1/{f}" for f in sub_bb["octave_fraction"]]
            ax.plot(
                x_labels,
                sub_bb["f1_score"],
                marker="o",
                linewidth=2.0,
                label=labels_map[bb],
                color=colors_map[bb],
            )
        ax.set_title(f"Scenario: {scen}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Octave Resolution")
        ax.set_ylabel("Binary F1-Score (Target vs Spurious)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        f"Target Source Isolation F1-Score vs Octave Resolution (cut_secs={FIXED_CUT_SECS})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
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

    scenarios = build_scenarios(classes_sorted, explicit_targets=args.target_classes)
    print(f"[ISOLATION] Scenari operativi attivi: {scenarios}", flush=True)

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

    all_metrics_rows = []
    all_spurious_rows = []

    for fraction in args.fractions:
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"\n[ISOLATION] Evaluating 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )

        bufs = {
            "naive_resynthesis": [],
            "cross_raw": [],
            "refined": [],
            "oracle": [],
        }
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

                bufs["naive_resynthesis"].append(F.normalize(emb_naive.float(), p=2, dim=-1).cpu().numpy())
                bufs["cross_raw"].append(F.normalize(emb_cross_raw.float(), p=2, dim=-1).cpu().numpy())
                bufs["refined"].append(F.normalize(emb_refined.float(), p=2, dim=-1).cpu().numpy())
                bufs["oracle"].append(F.normalize(emb_oracle.float(), p=2, dim=-1).cpu().numpy())

        y_true = np.concatenate(labels_buf, axis=0)

        for scen_name, target_class_list in scenarios.items():
            target_indices = [classes_sorted.index(c) for c in target_class_list if c in classes_sorted]
            if not target_indices:
                continue

            for bb_name, bb_list in bufs.items():
                X_bb = np.concatenate(bb_list, axis=0)
                metrics, top_spurious = evaluate_ovr_probe(
                    X_bb, y_true, target_indices, classes_sorted, args.n_splits, seed
                )
                if metrics is None:
                    continue

                row = {
                    "cut_secs": cut_secs,
                    "octave_fraction": fraction,
                    "scenario": scen_name,
                    "target_classes": "|".join(target_class_list),
                    "backbone": bb_name,
                    **metrics,
                }
                all_metrics_rows.append(row)

                for rank_i, sp in enumerate(top_spurious, start=1):
                    all_spurious_rows.append({
                        "cut_secs": cut_secs,
                        "octave_fraction": fraction,
                        "scenario": scen_name,
                        "backbone": bb_name,
                        "rank": rank_i,
                        **sp,
                    })

    df_metrics = pd.DataFrame(all_metrics_rows)
    df_spurious = pd.DataFrame(all_spurious_rows)

    df_metrics.to_csv(os.path.join(args.output_dir, "target_isolation_metrics.csv"), index=False)
    df_spurious.to_csv(os.path.join(args.output_dir, "top_spurious_contaminants.csv"), index=False)

    if not df_metrics.empty:
        plot_isolation_curves(
            df_metrics, os.path.join(args.output_dir, "target_isolation_f1_vs_fraction.png")
        )

    print("\n======================================================================================")
    print(f"TARGET SOURCE ISOLATION COMPLETED (cut_secs={cut_secs}, N={args.samples_per_class}/class)")
    print(f"Results exported to: {args.output_dir}")
    print("======================================================================================\n", flush=True)

    test_dataset.close()


if __name__ == "__main__":
    main()

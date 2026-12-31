import os
import sys
import argparse
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)

from validation.stage_separability_audit import compute_stage_geometry
from validation.target_source_isolation import build_scenarios, evaluate_ovr_probe

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthetic WAV vs MP3 Robustness Comparison (paired from HDF5 caches)"
    )
    parser.add_argument("--wav_cache_dir", type=str, required=True)
    parser.add_argument("--mp3_cache_dir", type=str, required=True)
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "06_wav_vs_mp3"),
    )
    return parser.parse_args()


def compute_f05(precision, recall):
    denom = (0.25 * precision) + recall
    return float((1.25 * precision * recall) / denom) if denom > 0 else 0.0


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    band_labels = ["0_subbass", "1_midlow", "2_midhigh", "3_high"]
    stage_sources = {
        "1a_latent_zq_octave": ("pooled", "1a_latent_zq_octave"),
        "2a_mel_cross_raw": ("pooled", "2a_mel_cross_raw"),
        "2b_mel_refined": ("pooled", "2b_mel_refined"),
        "3c_clap_refined": ("clap_embeddings", "refined"),
        "3d_clap_oracle": ("clap_embeddings", "oracle"),
    }

    summary_rows = []
    macro_rows = []
    iso_rows = []
    sep_rows = []

    for fraction in sorted(args.fractions):
        wav_h5 = os.path.join(args.wav_cache_dir, f"fraction_1_{fraction}.h5")
        mp3_h5 = os.path.join(args.mp3_cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(wav_h5) or not os.path.exists(mp3_h5):
            print(f"[SKIP] Cache mancante per 1/{fraction}-oct (WAV o MP3).", flush=True)
            continue

        print(f"[WAV vs MP3] Confronto 1/{fraction}-octave...", flush=True)
        with h5py.File(wav_h5, "r") as hw, h5py.File(mp3_h5, "r") as hm:
            y_wav = hw["y_true"][:]
            y_mp3 = hm["y_true"][:]
            assert np.array_equal(y_wav, y_mp3), (
                f"Ordine campioni non allineato tra WAV e MP3 per 1/{fraction}-oct!"
            )
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hw["classes"][:]]

            # 1. Metriche spettrali e latenti (paired)
            row = {
                "cut_secs": int(args.cut_secs),
                "octave_fraction": int(fraction),
                "n_samples": int(len(y_wav)),
            }
            for key_grp, key_name in [
                ("spectral_metrics", "mel_cross_raw_mae"),
                ("spectral_metrics", "mel_refined_mae"),
                ("spectral_metrics", "mel_cross_raw_snr_db"),
                ("spectral_metrics", "mel_refined_snr_db"),
                ("latent_metrics", "latent_zq_l2"),
                ("latent_metrics", "latent_zq_cos"),
                ("tokens", "tok_acc_q0_pct"),
            ]:
                if key_grp in hw and key_name in hw[key_grp]:
                    v_w = hw[key_grp][key_name][:]
                    v_m = hm[key_grp][key_name][:]
                    diff = v_m - v_w
                    row[f"{key_name}_wav"] = float(np.mean(v_w))
                    row[f"{key_name}_mp3"] = float(np.mean(v_m))
                    row[f"{key_name}_delta"] = float(np.mean(diff))
                    row[f"{key_name}_delta_std"] = float(np.std(diff))
                    denom = abs(float(np.mean(v_w))) + 1e-12
                    row[f"{key_name}_rel_pct"] = float((np.mean(diff) / denom) * 100.0)

            # 2. Macro-bande latenti + consistenza diretta token L1 WAV vs MP3
            idx_oct_w = hw["tokens"]["indices_oct"][:, 0, :, :]
            idx_oct_m = hm["tokens"]["indices_oct"][:, 0, :, :]
            idx_mel_w = hw["tokens"]["indices_mel"][:, 0, :, :]
            idx_mel_m = hm["tokens"]["indices_mel"][:, 0, :, :]
            l2_w = hw["latent_metrics"]["macro_band_l2"][:]
            l2_m = hm["latent_metrics"]["macro_band_l2"][:]
            H_lat = idx_oct_w.shape[1]
            macro_bins = H_lat // 4

            for b_idx, b_name in enumerate(band_labels):
                h0, h1 = b_idx * macro_bins, (b_idx + 1) * macro_bins
                acc_w = (idx_mel_w[:, h0:h1, :] == idx_oct_w[:, h0:h1, :]).mean(axis=(1, 2)) * 100.0
                acc_m = (idx_mel_m[:, h0:h1, :] == idx_oct_m[:, h0:h1, :]).mean(axis=(1, 2)) * 100.0
                wav_mp3_tok_agree = (idx_oct_w[:, h0:h1, :] == idx_oct_m[:, h0:h1, :]).mean(axis=(1, 2)) * 100.0
                macro_rows.append({
                    "octave_fraction": int(fraction),
                    "macro_band": b_name,
                    "l2_wav": float(np.mean(l2_w[:, b_idx])),
                    "l2_mp3": float(np.mean(l2_m[:, b_idx])),
                    "l2_delta": float(np.mean(l2_m[:, b_idx] - l2_w[:, b_idx])),
                    "tok_acc_wav_pct": float(np.mean(acc_w)),
                    "tok_acc_mp3_pct": float(np.mean(acc_m)),
                    "tok_acc_delta_pp": float(np.mean(acc_m - acc_w)),
                    "wav_mp3_l1_agreement_pct": float(np.mean(wav_mp3_tok_agree)),
                })

            # 3. Separabilita' globale (stage chiave)
            for stg, (grp, key) in stage_sources.items():
                gw, _, _, _ = compute_stage_geometry(hw[grp][key][:], y_wav, classes_sorted)
                gm, _, _, _ = compute_stage_geometry(hm[grp][key][:], y_mp3, classes_sorted)
                sep_rows.append({
                    "octave_fraction": int(fraction),
                    "stage": stg,
                    "knn_1_acc_wav": gw["knn_1_acc_pct"],
                    "knn_1_acc_mp3": gm["knn_1_acc_pct"],
                    "knn_1_acc_delta_pp": gm["knn_1_acc_pct"] - gw["knn_1_acc_pct"],
                    "silhouette_wav": gw["semantic_silhouette"],
                    "silhouette_mp3": gm["semantic_silhouette"],
                    "silhouette_delta": gm["semantic_silhouette"] - gw["semantic_silhouette"],
                    "cosine_margin_wav": gw["cosine_margin"],
                    "cosine_margin_mp3": gm["cosine_margin"],
                    "cosine_margin_delta": gm["cosine_margin"] - gw["cosine_margin"],
                })
                if stg == "3c_clap_refined":
                    row["clap_refined_knn1_wav"] = gw["knn_1_acc_pct"]
                    row["clap_refined_knn1_mp3"] = gm["knn_1_acc_pct"]
                    row["clap_refined_knn1_delta_pp"] = gm["knn_1_acc_pct"] - gw["knn_1_acc_pct"]

            # 4. Target-vs-Spurious Isolation
            scenarios = build_scenarios(classes_sorted)
            for scen_name, target_list in scenarios.items():
                t_idx = [classes_sorted.index(c) for c in target_list if c in classes_sorted]
                if not t_idx:
                    continue
                for bb in ["cross_raw", "refined", "oracle"]:
                    mw, _ = evaluate_ovr_probe(
                        hw["clap_embeddings"][bb][:], y_wav, t_idx, classes_sorted, args.n_splits, args.seed
                    )
                    mm, _ = evaluate_ovr_probe(
                        hm["clap_embeddings"][bb][:], y_mp3, t_idx, classes_sorted, args.n_splits, args.seed
                    )
                    if mw is None or mm is None:
                        continue
                    f05_w = compute_f05(mw["precision"], mw["recall"])
                    f05_m = compute_f05(mm["precision"], mm["recall"])
                    iso_rows.append({
                        "octave_fraction": int(fraction),
                        "scenario": scen_name,
                        "backbone": bb,
                        "f05_wav": f05_w,
                        "f05_mp3": f05_m,
                        "f05_delta": f05_m - f05_w,
                        "f1_wav": mw["f1_score"],
                        "f1_mp3": mm["f1_score"],
                        "f1_delta": mm["f1_score"] - mw["f1_score"],
                        "roc_auc_wav": mw["roc_auc"],
                        "roc_auc_mp3": mm["roc_auc"],
                        "roc_auc_delta": mm["roc_auc"] - mw["roc_auc"],
                        "fpr_wav_pct": mw["spurious_fpr_pct"],
                        "fpr_mp3_pct": mm["spurious_fpr_pct"],
                        "fpr_delta_pp": mm["spurious_fpr_pct"] - mw["spurious_fpr_pct"],
                    })

        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows).sort_values("octave_fraction").reset_index(drop=True)
    df_mac = pd.DataFrame(macro_rows)
    df_sep = pd.DataFrame(sep_rows)
    df_iso = pd.DataFrame(iso_rows)

    # 5. Indice bonus: |Delta_codec| vs |Delta_resolution| (frazione adiacente successiva)
    for col_base in ["mel_refined_mae", "latent_zq_l2", "clap_refined_knn1"]:
        w_col = f"{col_base}_wav"
        d_col = f"{col_base}_delta" if col_base != "clap_refined_knn1" else f"{col_base}_delta_pp"
        if w_col in df_sum.columns and d_col in df_sum.columns:
            res_deltas = df_sum[w_col].diff().abs()
            df_sum[f"{col_base}_abs_delta_res_prev"] = res_deltas
            df_sum[f"{col_base}_codec_to_res_ratio"] = df_sum[d_col].abs() / (res_deltas + 1e-12)

    df_sum.to_csv(os.path.join(args.output_dir, "wav_vs_mp3_summary.csv"), index=False)
    df_mac.to_csv(os.path.join(args.output_dir, "wav_vs_mp3_macro_bands.csv"), index=False)
    df_sep.to_csv(os.path.join(args.output_dir, "wav_vs_mp3_separability.csv"), index=False)
    df_iso.to_csv(os.path.join(args.output_dir, "wav_vs_mp3_isolation.csv"), index=False)

    # 6. Plot compatto 1x3
    if not df_sum.empty:
        x_lbls = [f"1/{f}" for f in df_sum["octave_fraction"]]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        if "latent_zq_l2_wav" in df_sum.columns:
            axes[0].plot(x_lbls, df_sum["latent_zq_l2_wav"], marker="o", label="WAV", linewidth=2)
            axes[0].plot(x_lbls, df_sum["latent_zq_l2_mp3"], marker="s", linestyle="--", label="MP3", linewidth=2)
            axes[0].set_title("Latent Zq L2 Discrepancy")
            axes[0].set_ylabel("L2 distance")
            axes[0].set_xlabel("Octave Resolution")
            axes[0].grid(True, linestyle="--", alpha=0.3)
            axes[0].legend()

        if "clap_refined_knn1_wav" in df_sum.columns:
            axes[1].plot(x_lbls, df_sum["clap_refined_knn1_wav"], marker="o", label="WAV", linewidth=2)
            axes[1].plot(x_lbls, df_sum["clap_refined_knn1_mp3"], marker="s", linestyle="--", label="MP3", linewidth=2)
            axes[1].set_title("CLAP Refined kNN-1 Acc (%)")
            axes[1].set_ylabel("Accuracy (%)")
            axes[1].set_xlabel("Octave Resolution")
            axes[1].grid(True, linestyle="--", alpha=0.3)
            axes[1].legend()

        if not df_iso.empty:
            sub_ref = df_iso[df_iso["backbone"] == "refined"].groupby("octave_fraction")[["f05_wav", "f05_mp3"]].mean().reset_index()
            sub_ref = sub_ref.sort_values("octave_fraction")
            xl_i = [f"1/{f}" for f in sub_ref["octave_fraction"]]
            axes[2].plot(xl_i, sub_ref["f05_wav"], marker="o", label="WAV (mean F0.5)", linewidth=2)
            axes[2].plot(xl_i, sub_ref["f05_mp3"], marker="s", linestyle="--", label="MP3 (mean F0.5)", linewidth=2)
            axes[2].set_title("Target Isolation Mean F0.5")
            axes[2].set_ylabel("F0.5-Score")
            axes[2].set_xlabel("Octave Resolution")
            axes[2].set_ylim(0.0, 1.05)
            axes[2].grid(True, linestyle="--", alpha=0.3)
            axes[2].legend()

        fig.suptitle(f"WAV vs MP3 Robustness Check (cut_secs={args.cut_secs})", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "wav_vs_mp3_comparison.png"), dpi=250, bbox_inches="tight")
        plt.close(fig)

    print(f"\n[WAV vs MP3] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

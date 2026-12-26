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

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Failure Modes Analysis & Diagnostic Spectrograms (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--top_k_pairs", type=int, default=4, help="Number of worst confusion pairs to plot per fraction")
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "03_failure_modes"),
    )
    return parser.parse_args()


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
        f"1/{meta_info['fraction']}-oct | cut_secs={meta_info['cut_secs']} | "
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
    os.makedirs(args.output_dir, exist_ok=True)

    all_top_pairs = []
    all_sample_details = []

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[FAILURE MODES] Analisi da cache per 1/{fraction}-octave ({h5_path})...", flush=True)
        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            cut_secs = int(hf.attrs.get("cut_secs", args.cut_secs))
            num_classes = len(classes_sorted)

            X_ref = hf["clap_embeddings"]["refined"][:]
            X_ora = hf["clap_embeddings"]["oracle"][:]

            latent_l2_arr = hf["latent_metrics"]["latent_zq_l2"][:]
            tok_acc_arr = hf["tokens"]["tok_acc_q0_pct"][:]
            mae_ref_arr = hf["spectral_metrics"]["mel_refined_mae"][:]

            oct_dset = hf["spectrograms"]["oct"]
            cross_dset = hf["spectrograms"]["cross_raw"]
            ref_dset = hf["spectrograms"]["refined"]
            ora_dset = hf["spectrograms"]["oracle"]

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

                worst_local = int(cand_indices[int(np.argmax(latent_l2_arr[cand_indices]))])
                meta = {
                    "rank": rank_idx,
                    "fraction": fraction,
                    "cut_secs": cut_secs,
                    "true_class": row["true_class"],
                    "confused_with": row["confused_with"],
                    "sample_idx": worst_local,
                    "latent_l2": float(latent_l2_arr[worst_local]),
                    "tok_acc": float(tok_acc_arr[worst_local]),
                    "mae_ref": float(mae_ref_arr[worst_local]),
                }
                all_sample_details.append(meta)

                fname = (
                    f"failure_{rank_idx}_{sanitize_name(row['true_class'])}"
                    f"_vs_{sanitize_name(row['confused_with'])}_1_{fraction}.png"
                )
                plot_failure_panel(
                    oct_dset[worst_local].astype(np.float32),
                    cross_dset[worst_local].astype(np.float32),
                    ref_dset[worst_local].astype(np.float32),
                    ora_dset[worst_local].astype(np.float32),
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

    print(f"\n[FAILURE MODES] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

import os
import sys
import argparse
import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage-by-Stage Inter-Class Separability Audit (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "01_stage_separability"),
    )
    return parser.parse_args()


def compute_stage_geometry(X_norm, y_true, classes):
    num_classes = len(classes)

    sim_mat = np.clip(X_norm @ X_norm.T, -1.0, 1.0)
    dist_mat = 1.0 - sim_mat

    sil_samples = silhouette_samples(dist_mat, y_true, metric="precomputed")
    sil_global = float(np.mean(sil_samples))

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
    os.makedirs(args.output_dir, exist_ok=True)

    stage_sources = {
        "0_octave_input": ("pooled", "0_octave_input"),
        "1a_latent_zq_octave": ("pooled", "1a_latent_zq_octave"),
        "1b_latent_zq_mel_oracle": ("pooled", "1b_latent_zq_mel_oracle"),
        "2a_mel_cross_raw": ("pooled", "2a_mel_cross_raw"),
        "2b_mel_refined": ("pooled", "2b_mel_refined"),
        "2c_mel_oracle": ("pooled", "2c_mel_oracle"),
        "3a_clap_resynthesis_naive": ("clap_embeddings", "naive"),
        "3b_clap_cross_raw": ("clap_embeddings", "cross_raw"),
        "3c_clap_refined": ("clap_embeddings", "refined"),
        "3d_clap_oracle": ("clap_embeddings", "oracle"),
    }

    all_global_rows = []
    all_class_rows = []
    pairwise_shift_rows = []

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[AUDIT] Analisi da cache per 1/{fraction}-octave ({h5_path})...", flush=True)
        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            cut_secs = int(hf.attrs.get("cut_secs", args.cut_secs))
            samples_per_class = int(hf.attrs.get("samples_per_class", args.samples_per_class))
            stage_arrays = {stg: hf[grp][key][:] for stg, (grp, key) in stage_sources.items()}

        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        stage_conf_mats = {}
        for stg, X_stg in stage_arrays.items():
            g_met, df_cls, knn_conf, class_dist = compute_stage_geometry(X_stg, y_true, classes_sorted)

            g_met["cut_secs"] = cut_secs
            g_met["samples_per_class"] = samples_per_class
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

    pd.DataFrame(all_global_rows).to_csv(
        os.path.join(args.output_dir, "stage_separability_global.csv"), index=False
    )
    pd.concat(all_class_rows, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "stage_separability_per_class.csv"), index=False
    )
    pd.DataFrame(pairwise_shift_rows).to_csv(
        os.path.join(args.output_dir, "pairwise_confusion_trajectory.csv"), index=False
    )

    print(f"\n[AUDIT] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

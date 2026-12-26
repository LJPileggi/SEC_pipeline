import os
import sys
import json
import argparse
import h5py
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Latent & Codebook Deep Diagnostics (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "05_vae_latent_diagnostics"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    band_labels = ["0_subbass", "1_midlow", "2_midhigh", "3_high"]

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[DIAGNOSE] Analisi codebook/macro-bande da cache per 1/{fraction}-octave ({h5_path})...", flush=True)
        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_list = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            num_classes = len(classes_list)
            num_embeddings = int(hf.attrs.get("num_embeddings", 1024))

            indices_mel = hf["tokens"]["indices_mel"][:]  # [N, Q, H, W]
            indices_oct = hf["tokens"]["indices_oct"][:]  # [N, Q, H, W]
            macro_band_l2 = hf["latent_metrics"]["macro_band_l2"][:]    # [N, 4]
            macro_band_cos = hf["latent_metrics"]["macro_band_cos"][:]  # [N, 4]

        l1_indices_mel = indices_mel[:, 0, :, :]  # [N, H, W]
        l1_indices_oct = indices_oct[:, 0, :, :]  # [N, H, W]
        H_lat = l1_indices_mel.shape[1]
        macro_bins = H_lat // 4

        token_usage_per_class = {c: np.zeros(num_embeddings, dtype=np.float64) for c in classes_list}
        class_macro_band_metrics = {
            c: {"l2": [[] for _ in range(4)], "cos": [[] for _ in range(4)], "tok_acc": [[] for _ in range(4)]}
            for c in classes_list
        }
        sample_discrepancy_records = []

        n_samples = len(y_true)
        for i in range(n_samples):
            c_name = classes_list[int(y_true[i])]
            oct_tokens = l1_indices_oct[i].ravel()
            np.add.at(token_usage_per_class[c_name], oct_tokens, 1.0)

            macro_l2_vals = []
            for m_idx in range(4):
                h_start = m_idx * macro_bins
                h_end = (m_idx + 1) * macro_bins

                l2_val = float(macro_band_l2[i, m_idx])
                cos_val = float(macro_band_cos[i, m_idx])
                tok_match = float(
                    np.mean(l1_indices_mel[i, h_start:h_end, :] == l1_indices_oct[i, h_start:h_end, :]) * 100.0
                )

                class_macro_band_metrics[c_name]["l2"][m_idx].append(l2_val)
                class_macro_band_metrics[c_name]["cos"][m_idx].append(cos_val)
                class_macro_band_metrics[c_name]["tok_acc"][m_idx].append(tok_match)
                macro_l2_vals.append(l2_val)

            sample_discrepancy_records.append({
                "sample_idx": i,
                "class": c_name,
                "total_l2_dist": float(np.mean(macro_l2_vals)),
                "l2_band_0_subbass": macro_l2_vals[0],
                "l2_band_1_midlow": macro_l2_vals[1],
                "l2_band_2_midhigh": macro_l2_vals[2],
                "l2_band_3_high": macro_l2_vals[3],
            })

        # 1. Report bande frequenziali latenti
        band_summary_rows = []
        for c_name in classes_list:
            row = {"class": c_name}
            for h, label in enumerate(band_labels):
                row[f"l2_band_{label}"] = float(np.mean(class_macro_band_metrics[c_name]["l2"][h])) if class_macro_band_metrics[c_name]["l2"][h] else np.nan
                row[f"cos_band_{label}"] = float(np.mean(class_macro_band_metrics[c_name]["cos"][h])) if class_macro_band_metrics[c_name]["cos"][h] else np.nan
                row[f"acc_band_{label}"] = float(np.mean(class_macro_band_metrics[c_name]["tok_acc"][h])) if class_macro_band_metrics[c_name]["tok_acc"][h] else np.nan
            band_summary_rows.append(row)

        df_bands = pd.DataFrame(band_summary_rows)
        df_bands.to_csv(os.path.join(frac_dir, "latent_bands_discrepancy.csv"), index=False)

        # 2. Matrice di sovrapposizione dei token
        normalized_occupancy = {}
        for c_name in classes_list:
            tot = token_usage_per_class[c_name].sum()
            normalized_occupancy[c_name] = token_usage_per_class[c_name] / (tot + 1e-10)

        token_overlap_matrix = np.zeros((num_classes, num_classes), dtype=np.float32)
        for i, c1 in enumerate(classes_list):
            for j, c2 in enumerate(classes_list):
                token_overlap_matrix[i, j] = np.sum(np.minimum(normalized_occupancy[c1], normalized_occupancy[c2]))

        pd.DataFrame(token_overlap_matrix, index=classes_list, columns=classes_list).to_csv(
            os.path.join(frac_dir, "token_overlap_matrix.csv")
        )

        # 3. Identificazione dei token più contesi
        overall_usage = np.zeros(num_embeddings, dtype=np.float64)
        for c_name in classes_list:
            overall_usage += normalized_occupancy[c_name]

        contested_tokens = []
        for tidx in np.argsort(overall_usage)[::-1][:50]:
            if overall_usage[tidx] > 0:
                sharing_classes = [c for c in classes_list if normalized_occupancy[c][tidx] > 0.005]
                contested_tokens.append({
                    "token_id": int(tidx),
                    "total_usage_score": float(overall_usage[tidx]),
                    "num_sharing_classes": len(sharing_classes),
                    "classes": sharing_classes,
                })

        with open(os.path.join(frac_dir, "top_contested_tokens.json"), "w") as f:
            json.dump(contested_tokens, f, indent=2)

        # 4. Ranking dei campioni più problematici
        df_samples = pd.DataFrame(sample_discrepancy_records).sort_values(by="total_l2_dist", ascending=False)
        df_samples.to_csv(os.path.join(frac_dir, "hardest_samples_discrepancy.csv"), index=False)

        print(f"  [OK] Diagnostica completata per 1/{fraction}-oct -> {frac_dir}", flush=True)

    print(f"\n[DIAGNOSE] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

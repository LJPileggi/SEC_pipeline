import os
import sys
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
        description="Spectral & Latent Reconstruction Metrics (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "00_reconstruction_metrics"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_global_rows = []
    all_class_rows = []

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[RECON] Analisi da cache per 1/{fraction}-octave ({h5_path})...", flush=True)
        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            cut_secs = int(hf.attrs.get("cut_secs", args.cut_secs))
            samples_per_class = int(hf.attrs.get("samples_per_class", args.samples_per_class))
            n_q = int(hf.attrs.get("num_quantizers", 4))

            data_cols = {}
            for k in hf["spectral_metrics"].keys():
                data_cols[k] = hf["spectral_metrics"][k][:]
            for k in ("latent_ze_l2", "latent_ze_cos", "latent_zq_l2", "latent_zq_cos"):
                data_cols[k] = hf["latent_metrics"][k][:]
            for q in range(n_q):
                tk = f"tok_acc_q{q}_pct"
                if tk in hf["tokens"]:
                    data_cols[tk] = hf["tokens"][tk][:]

        df_samples = pd.DataFrame(data_cols)
        df_samples["class"] = [classes_sorted[i] for i in y_true]
        df_samples["cut_secs"] = cut_secs
        df_samples["octave_fraction"] = fraction

        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)
        df_samples.to_csv(os.path.join(frac_dir, "per_sample_reconstruction_metrics.csv"), index=False)

        metric_cols = list(data_cols.keys())

        # Aggregazione globale
        g_row = {
            "cut_secs": cut_secs,
            "samples_per_class": samples_per_class,
            "octave_fraction": fraction,
        }
        for col in metric_cols:
            vals = df_samples[col].to_numpy()
            g_row[f"{col}_mean"] = float(np.mean(vals))
            g_row[f"{col}_std"] = float(np.std(vals))
        all_global_rows.append(g_row)

        # Aggregazione per classe
        for c_name in classes_sorted:
            df_c = df_samples[df_samples["class"] == c_name]
            if df_c.empty:
                continue
            c_row = {
                "cut_secs": cut_secs,
                "octave_fraction": fraction,
                "class": c_name,
                "n_samples": int(len(df_c)),
            }
            for col in metric_cols:
                c_row[f"{col}_mean"] = float(df_c[col].mean())
            all_class_rows.append(c_row)

    pd.DataFrame(all_global_rows).to_csv(
        os.path.join(args.output_dir, "reconstruction_metrics_global.csv"), index=False
    )
    pd.DataFrame(all_class_rows).to_csv(
        os.path.join(args.output_dir, "reconstruction_metrics_per_class.csv"), index=False
    )

    print(f"\n[RECON] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

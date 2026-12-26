import os
import sys
import argparse
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Latent & CLAP Embedding 2D Projections (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument("--method", type=str, default="auto", choices=["auto", "umap", "tsne", "pca"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(src_root, "results", "validation", "02_latent_and_embedding_umap"),
    )
    return parser.parse_args()


def project_2d(X, method, seed):
    if method == "auto":
        method = "umap" if HAS_UMAP else "tsne"

    if method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(n_components=2, metric="cosine", random_state=seed, n_neighbors=15, min_dist=0.1)
        return reducer.fit_transform(X), "UMAP"
    elif method == "tsne":
        n_samples = X.shape[0]
        perp = min(30, max(5, (n_samples - 1) // 3))
        reducer = TSNE(n_components=2, metric="cosine", perplexity=perp, random_state=seed, init="pca")
        return reducer.fit_transform(X), "t-SNE"
    else:
        reducer = PCA(n_components=2, random_state=seed)
        return reducer.fit_transform(X), "PCA"


def plot_projection(coords, y_true, classes, title, out_png, method_label):
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    cmap = plt.get_cmap("tab20", max(len(classes), 20))

    for c_idx, c_name in enumerate(classes):
        mask = (y_true == c_idx)
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=18,
            alpha=0.75,
            color=cmap(c_idx % 20),
            label=c_name,
        )

    ax.set_title(f"{title} ({method_label})")
    ax.set_xlabel(f"{method_label} 1")
    ax.set_ylabel(f"{method_label} 2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, ncol=1, frameon=False)
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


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

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[UMAP] Proiezioni 2D da cache per 1/{fraction}-octave...", flush=True)
        frac_dir = os.path.join(args.output_dir, f"fraction_1_{fraction}")
        os.makedirs(frac_dir, exist_ok=True)

        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            stage_arrays = {stg: hf[grp][key][:] for stg, (grp, key) in stage_sources.items()}

        for stg, X_stg in stage_arrays.items():
            coords, m_label = project_2d(X_stg, args.method, args.seed)
            out_csv = os.path.join(frac_dir, f"proj_2d_{stg}.csv")
            pd.DataFrame({
                "x": coords[:, 0],
                "y": coords[:, 1],
                "label_idx": y_true,
                "class": [classes_sorted[i] for i in y_true],
            }).to_csv(out_csv, index=False)

            out_png = os.path.join(frac_dir, f"proj_2d_{stg}.png")
            plot_projection(
                coords,
                y_true,
                classes_sorted,
                title=f"1/{fraction}-oct | {stg}",
                out_png=out_png,
                method_label=m_label,
            )

    print(f"\n[UMAP] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

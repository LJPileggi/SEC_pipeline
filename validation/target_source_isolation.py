import os
import sys
import argparse
import h5py
import numpy as np
import pandas as pd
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

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Target-vs-Spurious Acoustic Source Isolation (from HDF5 cache)"
    )
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--n_splits", type=int, default=5, help="Stratified K-Fold splits for OvR linear probe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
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


def build_scenarios(classes_sorted, explicit_targets=None):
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
        for c in classes_sorted[:3]:
            scenarios[c] = [c]

    return scenarios


def evaluate_ovr_probe(X_norm, y_true, target_indices, classes_sorted, n_splits, seed):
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


def plot_isolation_curves(df_metrics, cut_secs, out_path):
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
        f"Target Source Isolation F1-Score vs Octave Resolution (cut_secs={cut_secs})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_metrics_rows = []
    all_spurious_rows = []
    cut_secs_used = int(args.cut_secs)

    for fraction in args.fractions:
        h5_path = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Cache mancante per 1/{fraction}-oct: {h5_path}")

        print(f"\n[ISOLATION] Analisi da cache per 1/{fraction}-octave ({h5_path})...", flush=True)
        with h5py.File(h5_path, "r") as hf:
            y_true = hf["y_true"][:]
            classes_sorted = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["classes"][:]]
            cut_secs_used = int(hf.attrs.get("cut_secs", args.cut_secs))
            bufs = {
                "naive_resynthesis": hf["clap_embeddings"]["naive"][:],
                "cross_raw": hf["clap_embeddings"]["cross_raw"][:],
                "refined": hf["clap_embeddings"]["refined"][:],
                "oracle": hf["clap_embeddings"]["oracle"][:],
            }

        scenarios = build_scenarios(classes_sorted, explicit_targets=args.target_classes)
        for scen_name, target_class_list in scenarios.items():
            target_indices = [classes_sorted.index(c) for c in target_class_list if c in classes_sorted]
            if not target_indices:
                continue

            for bb_name, X_bb in bufs.items():
                metrics, top_spurious = evaluate_ovr_probe(
                    X_bb, y_true, target_indices, classes_sorted, args.n_splits, args.seed
                )
                if metrics is None:
                    continue

                all_metrics_rows.append({
                    "cut_secs": cut_secs_used,
                    "octave_fraction": fraction,
                    "scenario": scen_name,
                    "target_classes": "|".join(target_class_list),
                    "backbone": bb_name,
                    **metrics,
                })

                for rank_i, sp in enumerate(top_spurious, start=1):
                    all_spurious_rows.append({
                        "cut_secs": cut_secs_used,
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
            df_metrics,
            cut_secs_used,
            os.path.join(args.output_dir, "target_isolation_f1_vs_fraction.png"),
        )

    print(f"\n[ISOLATION] Completato. Output salvati in: {args.output_dir}\n", flush=True)


if __name__ == "__main__":
    main()

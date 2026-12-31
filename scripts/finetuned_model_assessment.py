import os
import sys
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

sys.path.insert(0, "/app")
from src.utils import HDF5EmbeddingDatasetsManager, get_config_from_yaml
from src.models import FinetunedModel


def plot_cm(cm, classes, path, title):
    plt.figure(figsize=(14, 12))
    im = plt.imshow(cm, interpolation="nearest", cmap="viridis")
    plt.title(title, fontsize=15)
    plt.colorbar(im)

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_root", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--results_base", required=True)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--batch_list", nargs="+", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes, _, _, _, _, _, _, _, _, _, _ = get_config_from_yaml(args.config_path)

    model = FinetunedModel(classes, device=device)
    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    for file_rel in args.batch_list:
        h5_path = os.path.join(args.local_root, file_rel)
        dir_rel = os.path.dirname(file_rel).lstrip("./")
        out_dir = os.path.join(args.results_base, dir_rel)
        os.makedirs(out_dir, exist_ok=True)

        manager = HDF5EmbeddingDatasetsManager(h5_path, "r")
        emb_dataset = manager.hf["embedding_dataset"]
        X = torch.from_numpy(emb_dataset["embeddings"][:]).float().to(device)
        raw_labels = emb_dataset["classes"][:]
        keys = emb_dataset["ID"][:]
        manager.close()

        if torch.isnan(X).any():
            n_nan = int(torch.isnan(X).sum().item())
            raise ValueError(f"Trovati {n_nan} valori NaN in {h5_path}. Controlla il preprocessing.")

        y_list = [
            class_to_idx[rl.decode("utf-8") if isinstance(rl, bytes) else rl]
            for rl in raw_labels
        ]
        y = torch.tensor(y_list, dtype=torch.long, device=device)

        with torch.no_grad():
            logits = model(X)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true = y.cpu().numpy()

        acc = accuracy_score(y_true, preds)
        p, r, f05, _ = precision_recall_fscore_support(
            y_true, preds, average="macro", beta=0.5, zero_division=0
        )
        p_class, r_class, f05_class, support = precision_recall_fscore_support(
            y_true, preds, average=None, beta=0.5, labels=np.arange(len(classes)), zero_division=0
        )
        cm = confusion_matrix(y_true, preds, labels=np.arange(len(classes)))

        pd.DataFrame([{"accuracy": acc, "precision": p, "recall": r, "f05": f05}]).to_csv(
            os.path.join(out_dir, "assessment_metrics.csv"), index=False
        )

        pd.DataFrame({
            "class": classes,
            "accuracy": r_class,
            "precision": p_class,
            "recall": r_class,
            "f05": f05_class,
            "support": support,
        }).to_csv(os.path.join(out_dir, "per_class_metrics.csv"), index=False)

        mis_mask = preds != y_true
        pd.DataFrame({
            "key": [k.decode("utf-8") if isinstance(k, bytes) else str(k) for k in keys[mis_mask]],
            "true": [classes[i] for i in y_true[mis_mask]],
            "pred": [classes[i] for i in preds[mis_mask]],
        }).to_csv(os.path.join(out_dir, "misclassified_keys.csv"), index=False)

        plot_cm(
            cm, classes,
            os.path.join(out_dir, "confusion_matrix.png"),
            f"Assessment: {dir_rel} | Acc: {acc:.4f} | F0.5: {f05:.4f}",
        )
        print(f"  [OK] {dir_rel} -> Acc={acc:.4f} | P={p:.4f} | R={r:.4f} | F0.5={f05:.4f}", flush=True)


if __name__ == "__main__":
    main()

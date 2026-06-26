"""
Evaluate the trained model on the test set.

Outputs:
  outputs/confusion_matrix.png
  outputs/evaluation_metrics.json   (overall accuracy + per-class P/R/F1)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CLASS_NAMES,
    DEVICE,
    MODEL_PATH,
    OUTPUTS_DIR,
    RAW_FOLDER_CLASSES,
    TEST_DIR,
    build_eval_transforms,
    load_trained_model,
    remap_to_binary,
)

CM_PATH = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
METRICS_PATH = os.path.join(OUTPUTS_DIR, "evaluation_metrics.json")


def plot_confusion_matrix(cm: np.ndarray, classes) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix (test set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(CM_PATH, dpi=120)
    plt.close(fig)
    print(f"[eval] Saved confusion matrix -> {CM_PATH}")


def main() -> int:
    if not os.path.isdir(TEST_DIR):
        print(f"[eval] No test data at {TEST_DIR}. Run `python download_dataset.py` first.")
        return 1
    if not os.path.exists(MODEL_PATH):
        print(f"[eval] No trained model at {MODEL_PATH}. Run `python train.py` first.")
        return 1

    print(f"[eval] Device: {DEVICE}")
    test_ds = datasets.ImageFolder(
        TEST_DIR, transform=build_eval_transforms(),
        target_transform=remap_to_binary,
    )
    if test_ds.classes != RAW_FOLDER_CLASSES:
        print(f"[eval] WARNING: ImageFolder classes {test_ds.classes} "
              f"!= {RAW_FOLDER_CLASSES}; binary remap assumes that order.")
    classes = CLASS_NAMES  # binary model outputs: NORMAL vs ABNORMAL
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    model = load_trained_model()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="[eval] testing"):
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    overall_acc = float(accuracy_score(all_labels, all_preds))
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(classes))))

    # ---- Save metrics JSON ---- #
    per_class = {}
    for cls in classes:
        r = report[cls]
        per_class[cls] = {
            "precision": round(r["precision"], 4),
            "recall": round(r["recall"], 4),
            "f1": round(r["f1-score"], 4),
            "support": int(r["support"]),
        }
    metrics = {
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "weighted_f1": round(report["weighted avg"]["f1-score"], 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": list(classes),
    }
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)

    # ---- Console summary ---- #
    print(f"\n[eval] Overall accuracy: {overall_acc:.4f}")
    print(f"{'class':<12}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}")
    print("-" * 45)
    for cls in classes:
        m = per_class[cls]
        print(f"{cls:<12}{m['precision']:>8.3f}{m['recall']:>8.3f}"
              f"{m['f1']:>8.3f}{m['support']:>9}")
    print("-" * 45)
    print(f"[eval] Saved metrics -> {METRICS_PATH}")

    plot_confusion_matrix(cm, classes)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Train DenseNet121 on the chest X-ray dataset in two phases.

Phase 1: freeze the pretrained backbone, train only the new classifier head.
Phase 2: unfreeze the last DenseNet block(s) and fine-tune with a low LR.

Outputs:
  models/densenet_gradcam.pt        best weights (by val accuracy)
  outputs/training_history.json     per-epoch metrics
  outputs/accuracy_plot.png         train/val accuracy curves
  outputs/loss_plot.png             train/val loss curves
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CLASS_NAMES,
    DEVICE,
    MODEL_PATH,
    NUM_CLASSES,
    OUTPUTS_DIR,
    RAW_FOLDER_CLASSES,
    TRAIN_DIR,
    build_eval_transforms,
    build_model,
    build_train_transforms,
    remap_to_binary,
)

HISTORY_PATH = os.path.join(OUTPUTS_DIR, "training_history.json")
ACC_PLOT_PATH = os.path.join(OUTPUTS_DIR, "accuracy_plot.png")
LOSS_PLOT_PATH = os.path.join(OUTPUTS_DIR, "loss_plot.png")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def build_loaders(batch_size: int, val_frac: float, num_workers: int, seed: int):
    """Train/val split from data/train. We use a held-out fraction for validation
    so the test set stays untouched until evaluate.py."""
    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(
            f"No training data at {TRAIN_DIR}. Run `python download_dataset.py` first."
        )

    full_train = datasets.ImageFolder(
        TRAIN_DIR, transform=build_train_transforms(),
        target_transform=remap_to_binary,
    )

    # Sanity check that folder order matches the raw layout we remap from.
    if full_train.classes != RAW_FOLDER_CLASSES:
        print(f"[train] WARNING: ImageFolder classes {full_train.classes} "
              f"!= config.RAW_FOLDER_CLASSES {RAW_FOLDER_CLASSES}. "
              f"Binary remap assumes the latter order.")

    n_total = len(full_train)
    n_val = int(n_total * val_frac)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=g)

    # Validation must use deterministic (non-augmenting) transforms. random_split
    # shares the underlying dataset, so wrap val indices with eval transforms.
    val_base = datasets.ImageFolder(
        TRAIN_DIR, transform=build_eval_transforms(),
        target_transform=remap_to_binary,
    )
    val_ds.dataset = val_base

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )

    # Class weights from the FULL training set targets (handles imbalance).
    # .targets holds raw folder indices, so remap to binary before counting.
    targets = [remap_to_binary(full_train.targets[i]) for i in train_ds.indices]
    counts = Counter(targets)
    print(f"[train] Train class counts: "
          f"{ {CLASS_NAMES[k]: counts.get(k, 0) for k in range(NUM_CLASSES)} }")
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (NUM_CLASSES * max(counts.get(c, 1), 1)) for c in range(NUM_CLASSES)],
        dtype=torch.float32,
    )
    return train_loader, val_loader, weights, CLASS_NAMES


# --------------------------------------------------------------------------- #
# Backbone freezing helpers
# --------------------------------------------------------------------------- #
def set_backbone_trainable(model: nn.Module, train_last_blocks: int = 0) -> None:
    """Freeze the DenseNet backbone, optionally leaving the last N blocks trainable.

    train_last_blocks=0 -> only the classifier head trains.
    train_last_blocks=2 -> denseblock4 + norm5 (and transition3) fine-tune.
    """
    # Freeze everything in features first.
    for p in model.features.parameters():
        p.requires_grad = False

    if train_last_blocks > 0:
        # Names within densenet121.features, last -> first.
        unfreeze_order = ["norm5", "denseblock4", "transition3", "denseblock3"]
        to_unfreeze = unfreeze_order[: train_last_blocks + 1]  # +1 so 'last 2 blocks' includes norm5
        for name in to_unfreeze:
            module = getattr(model.features, name, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True

    # Classifier head always trains.
    for p in model.classifier.parameters():
        p.requires_grad = True


def trainable_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, optimizer, train: bool, desc: str):
    model.train() if train else model.eval()
    running_loss, correct, seen = 0.0, 0, 0

    bar = tqdm(loader, desc=desc, leave=False)
    for images, labels in bar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        seen += images.size(0)
        bar.set_postfix(loss=f"{running_loss / seen:.4f}", acc=f"{correct / seen:.4f}")

    return running_loss / seen, correct / seen


def fit(model, train_loader, val_loader, criterion, optimizer, epochs,
        phase_name, history, best):
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, optimizer, train=True,
            desc=f"{phase_name} epoch {epoch}/{epochs} [train]",
        )
        va_loss, va_acc = run_epoch(
            model, val_loader, criterion, optimizer=None, train=False,
            desc=f"{phase_name} epoch {epoch}/{epochs} [val]",
        )
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["phase"].append(phase_name)

        flag = ""
        if va_acc > best["val_acc"]:
            best["val_acc"] = va_acc
            torch.save(model.state_dict(), MODEL_PATH)
            flag = "  <- new best, saved"
        print(f"[{phase_name}] epoch {epoch}/{epochs}  "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}{flag}")


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def save_plots(history: dict) -> None:
    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_acc"], label="train acc", marker="o", ms=3)
    plt.plot(epochs, history["val_acc"], label="val acc", marker="o", ms=3)
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title("Accuracy")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(ACC_PLOT_PATH, dpi=120); plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], label="train loss", marker="o", ms=3)
    plt.plot(epochs, history["val_loss"], label="val loss", marker="o", ms=3)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=120); plt.close()

    print(f"[train] Saved plots -> {ACC_PLOT_PATH}, {LOSS_PLOT_PATH}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Train DenseNet121 on chest X-rays.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=5, help="Phase 1 epochs.")
    parser.add_argument("--finetune-epochs", type=int, default=15, help="Phase 2 epochs.")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze-blocks", type=int, default=2,
                        help="How many trailing DenseNet blocks to fine-tune in phase 2.")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[train] Device: {DEVICE}")
    train_loader, val_loader, class_weights, classes = build_loaders(
        args.batch_size, args.val_frac, args.num_workers, args.seed
    )
    print(f"[train] Classes: {classes}")
    print(f"[train] Class weights: {class_weights.tolist()}")

    model = build_model(pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    history = {k: [] for k in
               ["train_loss", "train_acc", "val_loss", "val_acc", "phase"]}
    best = {"val_acc": -1.0}

    # -------- Phase 1: train head only -------- #
    print("\n========== Phase 1: train classifier head (backbone frozen) ==========")
    set_backbone_trainable(model, train_last_blocks=0)
    print(f"[train] Trainable params: {trainable_param_count(model):,}")
    opt1 = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=args.head_lr
    )
    fit(model, train_loader, val_loader, criterion, opt1,
        args.head_epochs, "phase1-head", history, best)

    # -------- Phase 2: fine-tune last blocks -------- #
    print(f"\n========== Phase 2: fine-tune last {args.unfreeze_blocks} block(s) ==========")
    set_backbone_trainable(model, train_last_blocks=args.unfreeze_blocks)
    print(f"[train] Trainable params: {trainable_param_count(model):,}")
    opt2 = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=args.finetune_lr
    )
    fit(model, train_loader, val_loader, criterion, opt2,
        args.finetune_epochs, "phase2-finetune", history, best)

    # -------- Persist history + plots -------- #
    history["best_val_acc"] = best["val_acc"]
    history["classes"] = list(classes)
    with open(HISTORY_PATH, "w") as fh:
        json.dump(history, fh, indent=2)
    print(f"[train] Saved history -> {HISTORY_PATH}")
    save_plots(history)

    print(f"\n[train] Best val accuracy: {best['val_acc']:.4f}")
    print(f"[train] Best weights -> {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

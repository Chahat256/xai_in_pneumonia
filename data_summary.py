"""
Count images per class/split and save the summary to outputs/dataset_summary.json.

The Streamlit dashboard reads this file to show the class distribution.
"""

from __future__ import annotations

import json
import os
import sys

from config import CLASS_NAMES, DATA_DIR, OUTPUTS_DIR, TEST_DIR, TRAIN_DIR

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")

SUMMARY_PATH = os.path.join(OUTPUTS_DIR, "dataset_summary.json")


def _count_images(folder: str) -> int:
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def summarize_split(split_dir: str) -> dict:
    counts = {}
    for cls in CLASS_NAMES:
        counts[cls] = _count_images(os.path.join(split_dir, cls))
    counts["total"] = sum(counts.values())
    return counts


def main() -> int:
    if not os.path.isdir(TRAIN_DIR):
        print(f"[summary] No data found at {DATA_DIR}.")
        print("[summary] Run `python download_dataset.py` first.")
        return 1

    summary = {
        "classes": CLASS_NAMES,
        "train": summarize_split(TRAIN_DIR),
        "test": summarize_split(TEST_DIR),
    }
    summary["total_images"] = summary["train"]["total"] + summary["test"]["total"]

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(SUMMARY_PATH, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Pretty print to the console.
    print("[summary] Image counts")
    print(f"{'class':<12}{'train':>8}{'test':>8}")
    print("-" * 28)
    for cls in CLASS_NAMES:
        print(f"{cls:<12}{summary['train'][cls]:>8}{summary['test'][cls]:>8}")
    print("-" * 28)
    print(f"{'total':<12}{summary['train']['total']:>8}{summary['test']['total']:>8}")
    print(f"\n[summary] Total images: {summary['total_images']}")
    print(f"[summary] Saved -> {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

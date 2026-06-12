"""
Download the chest X-ray dataset from Kaggle and unzip it into ./data.

Dataset: "Chest X-ray (COVID-19 & Pneumonia)" by Prashant Patel
https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia

After extraction the layout is expected to be:
    data/
      train/{COVID19,NORMAL,PNEUMONIA}/*.jpg
      test/{COVID19,NORMAL,PNEUMONIA}/*.jpg

Requires the Kaggle API and a configured kaggle.json token.
"""

from __future__ import annotations

import os
import sys
import zipfile

from config import DATA_DIR, TRAIN_DIR, TEST_DIR

KAGGLE_DATASET = "prashant268/chest-xray-covid19-pneumonia"

SETUP_INSTRUCTIONS = """
================================================================================
Kaggle API is not configured.

1. Install the Kaggle client (also in requirements.txt):
       pip install kaggle

2. Create an API token:
   - Go to https://www.kaggle.com/settings/account
   - Under "API", click "Create New Token". This downloads kaggle.json.

3. Place the token where the Kaggle client looks for it:
       mkdir -p ~/.kaggle
       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
       chmod 600 ~/.kaggle/kaggle.json

4. (Optional) Accept the dataset's terms once on its Kaggle page if prompted.

5. Re-run:
       python download_dataset.py
================================================================================
"""


def _already_downloaded() -> bool:
    """True if train/ and test/ already contain the class subfolders."""
    if not (os.path.isdir(TRAIN_DIR) and os.path.isdir(TEST_DIR)):
        return False
    train_sub = [d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))]
    return len(train_sub) >= 3


def _find_split_dirs(root: str):
    """Locate train/ and test/ anywhere under `root` (Kaggle zips often nest folders)."""
    for cur, dirs, _ in os.walk(root):
        lowered = {d.lower(): d for d in dirs}
        if "train" in lowered and "test" in lowered:
            return os.path.join(cur, lowered["train"]), os.path.join(cur, lowered["test"])
    return None, None


def main() -> int:
    if _already_downloaded():
        print(f"[download] Dataset already present under {DATA_DIR} — nothing to do.")
        print(f"           train: {TRAIN_DIR}")
        print(f"           test:  {TEST_DIR}")
        return 0

    # Import inside main so the setup message shows even if kaggle isn't installed.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except (ImportError, OSError):
        print(SETUP_INSTRUCTIONS)
        return 1

    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as exc:  # noqa: BLE001 - surface any auth/config problem clearly
        print(f"[download] Kaggle authentication failed: {exc}")
        print(SETUP_INSTRUCTIONS)
        return 1

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[download] Downloading '{KAGGLE_DATASET}' into {DATA_DIR} ...")
    print("[download] This is a few hundred MB and may take several minutes.")

    # Download the zip without auto-unzip so we can normalize the folder layout.
    api.dataset_download_files(KAGGLE_DATASET, path=DATA_DIR, unzip=False, quiet=False)

    zip_path = os.path.join(DATA_DIR, "chest-xray-covid19-pneumonia.zip")
    if not os.path.exists(zip_path):
        # Fall back to whatever .zip landed in DATA_DIR.
        zips = [f for f in os.listdir(DATA_DIR) if f.endswith(".zip")]
        if not zips:
            print("[download] ERROR: no zip file was downloaded.")
            return 1
        zip_path = os.path.join(DATA_DIR, zips[0])

    print(f"[download] Extracting {os.path.basename(zip_path)} ...")
    extract_root = os.path.join(DATA_DIR, "_extract")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)

    # Move the discovered train/ and test/ to data/train and data/test.
    src_train, src_test = _find_split_dirs(extract_root)
    if not src_train or not src_test:
        print("[download] ERROR: could not locate train/ and test/ in the archive.")
        print(f"           Inspect {extract_root} manually.")
        return 1

    import shutil

    for src, dst in ((src_train, TRAIN_DIR), (src_test, TEST_DIR)):
        if os.path.abspath(src) != os.path.abspath(dst):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.move(src, dst)

    # Tidy up intermediate artifacts.
    shutil.rmtree(extract_root, ignore_errors=True)
    try:
        os.remove(zip_path)
    except OSError:
        pass

    print("[download] Done.")
    print(f"           train: {TRAIN_DIR}")
    print(f"           test:  {TEST_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

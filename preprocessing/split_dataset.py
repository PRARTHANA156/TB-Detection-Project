"""
split_dataset.py
-----------------
STEP 1 (part B) - Split the organized dataset (dataset/organized/Normal,
dataset/organized/Tuberculosis) into train (70%) / val (15%) / test (15%)
folders, preserving class balance (stratified split).

Usage:
    python preprocessing/split_dataset.py
"""

import os
import sys
import shutil
import random
from glob import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, CLASS_NAMES,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, PROJECT_ROOT
)

ORGANIZED_DIR = os.path.join(PROJECT_ROOT, "dataset", "organized")


def split_class(class_name: str):
    src_dir = os.path.join(ORGANIZED_DIR, class_name)
    files = sorted(glob(os.path.join(src_dir, "*.png")))
    random.Random(RANDOM_SEED).shuffle(files)

    n = len(files)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    for split_name, split_files, split_root in [
        ("train", train_files, TRAIN_DIR),
        ("val", val_files, VAL_DIR),
        ("test", test_files, TEST_DIR),
    ]:
        dest_dir = os.path.join(split_root, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        for f in split_files:
            shutil.copy2(f, os.path.join(dest_dir, os.path.basename(f)))

    print(f"{class_name:15s} -> train: {len(train_files):4d}  "
          f"val: {len(val_files):4d}  test: {len(test_files):4d}  (total {n})")


def main():
    if not os.path.isdir(ORGANIZED_DIR):
        raise FileNotFoundError(
            "dataset/organized not found. Run organize_dataset.py first."
        )

    print("===== Splitting dataset (train/val/test = "
          f"{TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%}) =====")
    for class_name in CLASS_NAMES:
        split_class(class_name)

    print(f"\nSplit complete.\n  train -> {TRAIN_DIR}\n  val   -> {VAL_DIR}\n  test  -> {TEST_DIR}")


if __name__ == "__main__":
    main()

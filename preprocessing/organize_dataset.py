"""
organize_dataset.py
--------------------
STEP 1 (part A) - Organize the raw Kaggle "Chest Xray Masks and Labels"
dataset (Shenzhen + Montgomery) into class folders.

Kaggle dataset structure (after download & unzip):
    dataset/raw/CXR_png/CHNCXR_0001_0.png   <- Shenzhen, label suffix _0 = Normal
    dataset/raw/CXR_png/CHNCXR_0327_1.png   <- Shenzhen, label suffix _1 = TB
    dataset/raw/CXR_png/MCUCXR_0001_0.png   <- Montgomery, _0 = Normal
    dataset/raw/CXR_png/MCUCXR_0013_1.png   <- Montgomery, _1 = TB
    dataset/raw/masks/...                    <- lung masks (not required for
                                                 the BiomedCLIP classifier, but
                                                 kept for optional ROI cropping)

The label is encoded as the character immediately before ".png":
    _0 -> Normal
    _1 -> Tuberculosis

This script:
    1. Scans CXR_png for images.
    2. Removes corrupted / unreadable files.
    3. Copies each valid image into dataset/organized/Normal or
       dataset/organized/Tuberculosis.
    4. Prints a summary of how many images were found per class.

Usage:
    python preprocessing/organize_dataset.py
"""

import os
import sys
import shutil
from glob import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import IMAGES_DIR, RAW_DATA_DIR, PROJECT_ROOT
from utils.utils import is_image_valid

ORGANIZED_DIR = os.path.join(PROJECT_ROOT, "dataset", "organized")


def label_from_filename(filename: str) -> int:
    """
    Extract the binary label from a Shenzhen/Montgomery filename.
    e.g. 'CHNCXR_0327_1.png' -> 1 (Tuberculosis)
         'MCUCXR_0001_0.png' -> 0 (Normal)
    """
    stem = os.path.splitext(filename)[0]
    suffix = stem.split("_")[-1]
    return int(suffix)


def organize():
    if not os.path.isdir(IMAGES_DIR):
        raise FileNotFoundError(
            f"Could not find '{IMAGES_DIR}'.\n"
            f"Download the Kaggle dataset "
            f"'nikhilpandey360/chest-xray-masks-and-labels', unzip it, and "
            f"place the 'CXR_png' folder inside: {RAW_DATA_DIR}"
        )

    normal_dir = os.path.join(ORGANIZED_DIR, "Normal")
    tb_dir = os.path.join(ORGANIZED_DIR, "Tuberculosis")
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    all_images = sorted(glob(os.path.join(IMAGES_DIR, "*.png")))
    print(f"Found {len(all_images)} raw images in {IMAGES_DIR}")

    counts = {"Normal": 0, "Tuberculosis": 0}
    skipped_corrupt = 0
    skipped_label = 0

    for img_path in all_images:
        filename = os.path.basename(img_path)

        if not is_image_valid(img_path):
            skipped_corrupt += 1
            continue

        try:
            label = label_from_filename(filename)
        except (ValueError, IndexError):
            skipped_label += 1
            continue

        if label == 0:
            dest = os.path.join(normal_dir, filename)
            counts["Normal"] += 1
        elif label == 1:
            dest = os.path.join(tb_dir, filename)
            counts["Tuberculosis"] += 1
        else:
            skipped_label += 1
            continue

        shutil.copy2(img_path, dest)

    print("\n===== Dataset Organization Summary =====")
    print(f"Normal images:        {counts['Normal']}")
    print(f"Tuberculosis images:  {counts['Tuberculosis']}")
    print(f"Skipped (corrupted):  {skipped_corrupt}")
    print(f"Skipped (bad label):  {skipped_label}")
    print(f"Organized dataset written to: {ORGANIZED_DIR}")


if __name__ == "__main__":
    organize()

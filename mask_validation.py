from pathlib import Path
from PIL import Image
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "dataset" / "raw" / "CXR_png"
MASK_DIR = BASE_DIR / "dataset" / "raw" / "masks"

valid = 0
empty = 0
unreadable = 0
dimension_mismatch = 0

for mask_path in MASK_DIR.glob("*.png"):
    image_name = mask_path.stem.replace("_mask", "") + ".png"
    image_path = IMAGE_DIR / image_name

    try:
        with Image.open(mask_path) as mask:
            mask_array = np.array(mask.convert("L"))

        with Image.open(image_path) as image:
            image_size = image.size

        if mask_array.max() == mask_array.min():
            empty += 1
            continue

        if mask_array.shape[::-1] != image_size:
            dimension_mismatch += 1
            continue

        valid += 1

    except Exception as e:
        unreadable += 1
        print("Problem:", mask_path.name, e)

print("\n========== MASK VALIDATION ==========")
print("Valid masks:", valid)
print("Empty masks:", empty)
print("Unreadable masks:", unreadable)
print("Dimension mismatches:", dimension_mismatch)
print("Total checked:", valid + empty + unreadable + dimension_mismatch)

from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(__file__).resolve().parent

RAW = BASE / "dataset" / "raw" / "CXR_png"
MASKS = BASE / "dataset" / "raw" / "masks"
PROCESSED = BASE / "dataset" / "processed"
OUTPUT = BASE / "dataset" / "lung_masked"

print("\n========== CORRECTED LUNG MASK DATASET ==========")

# Create a flexible mask lookup
mask_lookup = {}

for mask_file in MASKS.glob("*.png"):
    key = mask_file.stem.replace("_mask", "")

    if key in mask_lookup:
        raise ValueError(f"Duplicate mask identifier: {key}")

    mask_lookup[key] = mask_file

print("Masks indexed:", len(mask_lookup))

total_saved = 0
total_skipped = 0

for split in ["train", "val", "test"]:
    for category in ["Normal", "Tuberculosis"]:

        source = PROCESSED / split / category
        destination = OUTPUT / split / category
        destination.mkdir(parents=True, exist_ok=True)

        saved = 0
        skipped = 0

        for image_file in source.glob("*.png"):

            raw_path = RAW / image_file.name
            mask_path = mask_lookup.get(image_file.stem)

            if not raw_path.exists() or mask_path is None:
                skipped += 1
                continue

            try:
                with Image.open(raw_path) as img:
                    image = np.array(img.convert("L"))

                with Image.open(mask_path) as m:
                    mask = np.array(m.convert("L"))

                if image.shape != mask.shape:
                    print("Dimension mismatch:", image_file.name)
                    skipped += 1
                    continue

                binary_mask = mask > 0

                if not binary_mask.any():
                    print("Empty mask:", mask_path.name)
                    skipped += 1
                    continue

                masked_image = image * binary_mask.astype(np.uint8)

                Image.fromarray(masked_image).save(
                    destination / image_file.name
                )

                saved += 1

            except Exception as error:
                print("Error:", image_file.name, error)
                skipped += 1

        total_saved += saved
        total_skipped += skipped

        print(
            f"{split}/{category}: "
            f"Saved={saved}, Skipped={skipped}"
        )

print("\n========== FINAL SUMMARY ==========")
print("Total saved:", total_saved)
print("Total skipped:", total_skipped)
print("Output:", OUTPUT)


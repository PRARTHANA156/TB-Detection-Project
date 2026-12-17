from pathlib import Path

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "dataset" / "processed"
RAW_IMAGES = BASE / "dataset" / "raw" / "CXR_png"
MASKS = BASE / "dataset" / "raw" / "masks"

mask_names = {
    f.stem.replace("_mask", "")
    for f in MASKS.glob("*.png")
}

print("\n========== MASK AVAILABILITY BY SPLIT ==========")

for split in ["train", "val", "test"]:
    total = 0
    matched = 0

    print(f"\n{split.upper()}")

    for category in ["Normal", "Tuberculosis"]:
        folder = PROCESSED / split / category

        files = [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() == ".png"
        ]

        category_matched = sum(
            1 for f in files if f.stem in mask_names
        )

        print(
            f"{category}: Total={len(files)}, "
            f"With masks={category_matched}, "
            f"Without masks={len(files)-category_matched}"
        )

        total += len(files)
        matched += category_matched

    print(f"TOTAL: {total}, WITH MASKS: {matched}, WITHOUT MASKS: {total-matched}")


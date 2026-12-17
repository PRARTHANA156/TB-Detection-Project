from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "dataset" / "raw" / "CXR_png"
MASKS = BASE / "dataset" / "raw" / "masks"
PROCESSED = BASE / "dataset" / "processed"

print("\n========== MISSING FILE DIAGNOSTIC ==========")

for split in ["train", "val", "test"]:
    for category in ["Normal", "Tuberculosis"]:

        source = PROCESSED / split / category

        missing_raw = []
        missing_mask = []
        available = 0

        for image_file in source.glob("*.png"):

            raw_path = RAW / image_file.name
            mask_path = MASKS / f"{image_file.stem}_mask.png"

            if not raw_path.exists():
                missing_raw.append(image_file.name)

            elif not mask_path.exists():
                missing_mask.append(image_file.name)

            else:
                available += 1

        print(f"\n{split}/{category}")
        print("Available image-mask pairs:", available)
        print("Missing raw images:", len(missing_raw))
        print("Missing masks:", len(missing_mask))

        if missing_raw:
            print("Raw image examples:", missing_raw[:5])

        if missing_mask:
            print("Mask examples:", missing_mask[:5])

print("\n========== DIAGNOSTIC COMPLETED ==========")

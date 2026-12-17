from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent

WHOLE = BASE / "dataset" / "processed"
MASKED = BASE / "dataset" / "lung_masked"
OUTPUT = BASE / "dataset" / "whole_matched"

total = 0

print("\n========== MATCHED WHOLE-IMAGE DATASET ==========")

for split in ["train", "val", "test"]:
    for category in ["Normal", "Tuberculosis"]:

        masked_folder = MASKED / split / category
        whole_folder = WHOLE / split / category
        output_folder = OUTPUT / split / category

        output_folder.mkdir(parents=True, exist_ok=True)

        copied = 0

        for masked_file in masked_folder.glob("*.png"):
            original_file = whole_folder / masked_file.name

            if not original_file.exists():
                print("Missing original:", masked_file.name)
                continue

            shutil.copy2(original_file, output_folder / masked_file.name)
            copied += 1

        total += copied
        print(f"{split}/{category}: {copied} images")

print("\nTotal matched whole images:", total)
print("Output:", OUTPUT)

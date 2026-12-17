from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

print("\n========== SPLIT-WISE IMAGE COUNTS ==========")

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for category in ["Normal", "Tuberculosis"]:
        folder = DATA_DIR / split / category

        if folder.exists():
            files = [
                f for f in folder.iterdir()
                if f.is_file()
            ]
            print(f"{category}: {len(files)}")
        else:
            print(f"{category}: Folder missing")


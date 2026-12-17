
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "raw" / "CXR_png"
MASK_DIR = BASE_DIR / "dataset" / "raw" / "masks"

def inspect_folder(folder, title):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    if not folder.exists():
        print("Folder not found:", folder)
        return

    files = [f for f in folder.rglob("*") if f.is_file()]

    print("Total files:", len(files))
    print("Extensions:", Counter(f.suffix.lower() for f in files))

    print("\nFirst 20 filenames:")
    for f in files[:20]:
        print(f.name)

inspect_folder(IMAGE_DIR, "CHEST X-RAY IMAGES")
inspect_folder(MASK_DIR, "LUNG MASKS")

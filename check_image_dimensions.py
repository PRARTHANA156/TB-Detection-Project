from pathlib import Path
from PIL import Image

BASE = Path(__file__).resolve().parent

RAW = BASE / "dataset" / "raw" / "CXR_png"
MASKS = BASE / "dataset" / "raw" / "masks"
PROCESSED = BASE / "dataset" / "processed"

samples = [
    ("train", "Normal"),
    ("val", "Tuberculosis"),
    ("test", "Normal")
]

print("\n========== IMAGE DIMENSION CHECK ==========")

for split, category in samples:
    folder = PROCESSED / split / category
    image_path = next(folder.glob("*.png"), None)

    if image_path is None:
        print(f"No PNG found: {split}/{category}")
        continue

    name = image_path.stem
    raw_path = RAW / f"{name}.png"
    mask_path = MASKS / f"{name}_mask.png"

    print(f"\nSample: {name}")

    for label, path in [
        ("Processed image", image_path),
        ("Raw image", raw_path),
        ("Lung mask", mask_path)
    ]:
        if path.exists():
            with Image.open(path) as img:
                print(f"{label}: {img.size}, mode={img.mode}")
        else:
            print(f"{label}: NOT FOUND")


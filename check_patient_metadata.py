from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "dataset" / "raw"

print("\n========== RAW DATASET FILES ==========")

for f in RAW.rglob("*"):
    if f.is_file() and f.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
        print(f.relative_to(BASE))

print("\n========== SAMPLE IMAGE IDENTIFIERS ==========")

image_dir = RAW / "CXR_png"

for f in sorted(image_dir.glob("*.png"))[:15]:
    print(f.stem)


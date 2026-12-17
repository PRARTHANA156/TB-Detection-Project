from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "dataset" / "raw" / "CXR_png"
MASK_DIR = BASE_DIR / "dataset" / "raw" / "masks"

images = {f.stem for f in IMAGE_DIR.glob("*.png")}
masks = {
    f.stem.replace("_mask", "")
    for f in MASK_DIR.glob("*.png")
}

matched = images & masks
missing = images - masks
extra = masks - images

print("\n========== IMAGE-MASK MATCHING ==========")
print("Total images:", len(images))
print("Total masks:", len(masks))
print("Matched image-mask pairs:", len(matched))
print("Images without masks:", len(missing))
print("Masks without images:", len(extra))

print("\nFirst 20 images without masks:")
for name in sorted(missing)[:20]:
    print(name)

print("\nFirst 20 matched pairs:")
for name in sorted(matched)[:20]:
    print(name)

from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "dataset" / "raw" / "CXR_png"
MASK_DIR = BASE_DIR / "dataset" / "raw" / "masks"

sample_names = [
    "CHNCXR_0001_0",
    "CHNCXR_0002_0",
    "CHNCXR_0003_0"
]

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for row, name in enumerate(sample_names):
    image_path = IMAGE_DIR / f"{name}.png"
    mask_path = MASK_DIR / f"{name}_mask.png"

    image = np.array(Image.open(image_path).convert("L"))
    mask = np.array(Image.open(mask_path).convert("L"))

    binary_mask = mask > 0
    masked_image = image * binary_mask

    axes[row, 0].imshow(image, cmap="gray")
    axes[row, 0].set_title(f"{name} - Original")

    axes[row, 1].imshow(mask, cmap="gray")
    axes[row, 1].set_title("Lung Mask")

    axes[row, 2].imshow(masked_image, cmap="gray")
    axes[row, 2].set_title("Masked X-ray")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.savefig("mask_visual_inspection.png", dpi=200)
plt.show()

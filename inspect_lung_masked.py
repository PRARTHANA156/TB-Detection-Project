from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "lung_masked"

normal_dir = DATA / "train" / "Normal"
tb_dir = DATA / "train" / "Tuberculosis"

samples = [
    next(normal_dir.glob("*.png")),
    sorted(normal_dir.glob("*.png"))[1],
    next(tb_dir.glob("*.png"))
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, path in zip(axes, samples):
    with Image.open(path) as img:
        ax.imshow(img, cmap="gray")

    ax.set_title(path.name)
    ax.axis("off")

plt.tight_layout()
plt.savefig("lung_masked_inspection_final.png", dpi=200)
plt.show()

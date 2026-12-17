from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "processed"

split_files = {}

for split in ["train", "val", "test"]:
    files = set()

    for category in ["Normal", "Tuberculosis"]:
        folder = DATA / split / category

        for f in folder.glob("*.png"):
            files.add(f.name)

    split_files[split] = files

print("\n========== SPLIT OVERLAP CHECK ==========")

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:
    overlap = split_files[a] & split_files[b]

    print(f"{a} vs {b}: {len(overlap)} overlapping filenames")

    for name in sorted(overlap)[:10]:
        print("  ", name)

print("\nTotal unique filenames:",
      len(set.union(*split_files.values())))


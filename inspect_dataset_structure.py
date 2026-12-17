from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

print("\n========== DATASET STRUCTURE ==========")

for path in sorted(DATASET_DIR.rglob("*")):
    if "venv" in path.parts:
        continue

    relative = path.relative_to(BASE_DIR)

    if path.is_dir():
        print("[DIR] ", relative)
    elif path.suffix.lower() in [
        ".csv", ".txt", ".json", ".yaml", ".yml"
    ]:
        print("[FILE]", relative)


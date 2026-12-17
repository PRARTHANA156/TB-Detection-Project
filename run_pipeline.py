"""
run_pipeline.py
----------------
Convenience entry point that runs the full pipeline end-to-end:

    1. Organize raw Kaggle dataset into class folders
    2. Split into train/val/test
    3. Train the BiomedCLIP classifier
    4. Evaluate on the test set

Grad-CAM, report generation, and the Streamlit app are run separately
since they operate on individual images / are interactive (see README.md).

Usage:
    python run_pipeline.py --steps organize split train evaluate
    python run_pipeline.py               # runs all four steps
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--steps", nargs="+",
        choices=["organize", "split", "train", "evaluate"],
        default=["organize", "split", "train", "evaluate"],
        help="Which pipeline steps to run, in order."
    )
    args = parser.parse_args()

    if "organize" in args.steps:
        print("\n" + "=" * 60 + "\nSTEP 1a: Organizing raw dataset\n" + "=" * 60)
        from preprocessing.organize_dataset import organize
        organize()

    if "split" in args.steps:
        print("\n" + "=" * 60 + "\nSTEP 1b: Splitting into train/val/test\n" + "=" * 60)
        from preprocessing.split_dataset import main as split_main
        split_main()

    if "train" in args.steps:
        print("\n" + "=" * 60 + "\nSTEP 2-3: Loading BiomedCLIP + Training\n" + "=" * 60)
        from training.train import main as train_main
        train_main()

    if "evaluate" in args.steps:
        print("\n" + "=" * 60 + "\nSTEP 4: Evaluating on test set\n" + "=" * 60)
        from evaluation.evaluate import evaluate
        evaluate()

    print("\nPipeline finished. Next steps:")
    print("  - Grad-CAM on a single image: "
          "python gradcam/gradcam.py --image <path>")
    print("  - Launch the web app:          "
          "streamlit run streamlit_app/app.py")


if __name__ == "__main__":
    sys.exit(main())

"""
generate_report_cli.py
----------------------
Command-line interface for the complete single-image workflow.

Pipeline:
    X-ray image
        ↓
    BiomedCLIP inference
        ↓
    Prediction + confidence
        ↓
    Grad-CAM
        ↓
    Automatic AI-assisted report
        ↓
    TXT + JSON + PDF

Usage:
    python generate_report_cli.py --image "path/to/xray.png"
"""

import os
import sys
import argparse


# ============================================================
# ADD PROJECT ROOT TO PYTHON PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

sys.path.append(PROJECT_ROOT)


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from utils.inference import predict_image
from report_generator.report_generator import generate_report


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate an AI-assisted Tuberculosis screening "
            "report from a chest X-ray."
        )
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the chest X-ray image"
    )

    parser.add_argument(
        "--patient-id",
        required=False,
        default=None,
        help="Optional patient/image ID"
    )

    args = parser.parse_args()

    image_path = os.path.abspath(args.image)

    # --------------------------------------------------------
    # CHECK IMAGE
    # --------------------------------------------------------

    if not os.path.exists(image_path):

        print("\n[ERROR] Image not found:")
        print(image_path)
        sys.exit(1)

    # --------------------------------------------------------
    # PATIENT / IMAGE ID
    # --------------------------------------------------------

    if args.patient_id:

        patient_id = args.patient_id

    else:

        # Use image filename without extension
        patient_id = os.path.splitext(
            os.path.basename(image_path)
        )[0]

    # --------------------------------------------------------
    # START
    # --------------------------------------------------------

    print("\n==========================================")
    print(" AI-ASSISTED TB SCREENING")
    print("==========================================")

    print(f"\nImage:")
    print(image_path)

    print(f"\nPatient/Image ID:")
    print(patient_id)

    # --------------------------------------------------------
    # RUN MODEL + GRAD-CAM
    # --------------------------------------------------------

    print("\n[INFO] Running BiomedCLIP inference...")
    print("[INFO] Generating Grad-CAM...\n")

    try:

        result = predict_image(image_path)

    except Exception as e:

        print("\n[ERROR] Inference failed.")
        print(f"Reason: {e}")
        sys.exit(1)

    # --------------------------------------------------------
    # EXTRACT RESULTS
    # --------------------------------------------------------

    prediction = result["prediction"]
    confidence = result["confidence"]
    cam = result["cam"]

    # --------------------------------------------------------
    # DISPLAY PREDICTION
    # --------------------------------------------------------

    print("\n------------------------------------------")
    print("MODEL RESULT")
    print("------------------------------------------")

    print(
        f"Prediction : {prediction}"
    )

    print(
        f"Confidence : {confidence * 100:.2f}%"
    )

    print(
        f"CAM Shape  : {cam.shape}"
    )

    # --------------------------------------------------------
    # GENERATE REPORT
    # --------------------------------------------------------

    print("\n[INFO] Generating automatic report...")

    try:

        report = generate_report(
            patient_id=patient_id,
            prediction=prediction,
            confidence=confidence,
            cam=cam,
            save_pdf=True
        )

    except Exception as e:

        print("\n[ERROR] Report generation failed.")
        print(f"Reason: {e}")
        sys.exit(1)

    # --------------------------------------------------------
    # DISPLAY REPORT DETAILS
    # --------------------------------------------------------

    print("\n==========================================")
    print(" REPORT GENERATED SUCCESSFULLY")
    print("==========================================")

    print(
        f"\nPrediction      : "
        f"{report['prediction']}"
    )

    print(
        f"Confidence      : "
        f"{report['confidence_score']}"
    )

    print(
        f"Affected Region : "
        f"{report['affected_region']}"
    )

    print("\nFiles generated:")

    print(
        f"\nTXT : {report['txt_path']}"
    )

    print(
        f"JSON: {report['json_path']}"
    )

    if "pdf_path" in report:

        print(
            f"PDF : {report['pdf_path']}"
        )

    print("\n==========================================")
    print(" Workflow completed.")
    print("==========================================\n")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
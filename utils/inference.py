"""
inference.py
------------
Single-image inference helper shared by report_generator and the Streamlit
app. Wraps model loading + prediction + confidence score (STEP 6) + Grad-CAM
(STEP 5) into one convenient function.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DEVICE, BEST_MODEL_PATH
from models.biomedclip_model import build_model
from gradcam.gradcam import run_gradcam

_model_cache = {}


def load_model():
    """Loads (and caches) the fine-tuned BiomedCLIP TB classifier."""
    if "model" in _model_cache:
        return _model_cache["model"]

    import torch
    model = build_model(DEVICE)
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    _model_cache["model"] = model
    return model


def predict_image(image_path: str) -> dict:
    """
    Runs the full inference pipeline on a single chest X-ray image.

    Returns a dict with:
        prediction   -> "Normal" | "Tuberculosis"
        confidence   -> float in [0, 1]
        overlay      -> Grad-CAM heatmap overlay (numpy RGB array)
        cam          -> raw normalized CAM array
    """
    model = load_model()
    result = run_gradcam(image_path, model=model, save=True)
    return result

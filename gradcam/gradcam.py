"""
gradcam.py
----------
STEP 5 - Explainable AI (Grad-CAM) for the fine-tuned BiomedCLIP classifier.

BiomedCLIP's visual encoder is a Vision Transformer (ViT-B/16), so classic
Grad-CAM (designed for CNN feature maps) is adapted here: we hook the patch
token activations coming out of the last transformer block, compute
gradients of the predicted class w.r.t. those tokens, weight each token by
its averaged gradient (as in Grad-CAM), and reshape the 1-D sequence of
patch tokens back into a 2-D spatial grid to produce a heatmap.

Usage:
    python gradcam/gradcam.py --image path/to/xray.png
"""

import os
import sys
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DEVICE, BEST_MODEL_PATH, GRADCAM_DIR, CLASS_NAMES, IMAGE_SIZE
from preprocessing.dataset import get_eval_transforms
from models.biomedclip_model import build_model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        # output shape for a ViT block: (B, N_tokens, C)  [N_tokens = 1 CLS + patches]
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        logits = self.model(input_tensor)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        score = logits[:, class_idx]
        score.backward(retain_graph=True)

        # activations/gradients: (1, N_tokens, C). Drop CLS token (index 0).
        acts = self.activations[0, 1:, :]      # (N_patches, C)
        grads = self.gradients[0, 1:, :]       # (N_patches, C)

        # Grad-CAM weight per channel = global-average-pooled gradient
        weights = grads.mean(dim=0)            # (C,)
        cam = (acts * weights).sum(dim=-1)     # (N_patches,)
        cam = F.relu(cam)

        n_patches = cam.shape[0]
        grid_size = int(n_patches ** 0.5)
        cam = cam[: grid_size * grid_size].reshape(grid_size, grid_size)

        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        print("CAM Min:", cam.min())
        print("CAM Max:", cam.max())

        probs = F.softmax(logits, dim=1)[0]
        return cam, class_idx, probs[class_idx].item()


def overlay_heatmap(original_pil: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Overlay a normalized [0,1] CAM heatmap on top of the original image."""
    original = np.array(original_pil.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB"))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original, 1 - alpha, heatmap, alpha, 0)
    return overlay


def run_gradcam(image_path: str, model=None, save: bool = True):
    if model is None:
        model = build_model(DEVICE)
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    original_pil = Image.open(image_path).convert("RGB")
    transform = get_eval_transforms()
    input_tensor = transform(original_pil).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad_(True)

    cam_engine = GradCAM(model, model.get_target_layer())
    cam, class_idx, confidence = cam_engine.generate(input_tensor)

    overlay = overlay_heatmap(original_pil, cam)

    if save:
        os.makedirs(GRADCAM_DIR, exist_ok=True)
        fname = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(GRADCAM_DIR, f"{fname}_gradcam.png")
        cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"[INFO] Grad-CAM heatmap saved to {out_path}")

    return {
        "prediction": CLASS_NAMES[class_idx],
        "confidence": confidence,
        "cam": cam,
        "overlay": overlay,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to a chest X-ray image")
    args = parser.parse_args()

    result = run_gradcam(args.image)
    print(f"Prediction: {result['prediction']}  |  Confidence: {result['confidence']*100:.2f}%")

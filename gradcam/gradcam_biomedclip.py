"""
Grad-CAM explainability for a BiomedCLIP (open_clip_torch) ViT-B/16 classifier.

Fixes the "CAM Min: 0.0 / CAM Max: 0.0" bug caused by:
  1. Hooking activations captured under torch.no_grad() (no graph -> no gradients)
  2. Using the deprecated/unreliable register_backward_hook on a transformer
     block, which often returns zero or misaligned gradients for modules
     with residual (multi-tensor) outputs.
  3. Averaging the CLS token in with the patch tokens instead of separating
     them before building the spatial map.

This module does NOT touch training, the dataset, or the checkpoint format.
It only loads the existing best_biomedclip_tb.pth and explains its predictions.

Usage:
    python gradcam_biomedclip.py --image path/to/xray.png \
        --checkpoint outputs/checkpoints/best_biomedclip_tb.pth \
        --out_dir outputs/gradcam
"""

import os
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import open_clip

CLASS_NAMES = ["Normal", "Tuberculosis"]
MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


# --------------------------------------------------------------------------
# 1. Model definition — must match the architecture used at training time
# --------------------------------------------------------------------------
class BiomedCLIPClassifier(nn.Module):
    """Same wrapper used for training: visual encoder (pooled embedding) -> linear head."""

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME)

        self.visual = model.visual
        embed_dim = getattr(self.visual, "output_dim", None) or 512
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.preprocess = preprocess

    def forward(self, x):
        features = self.visual(x)
        logits = self.classifier(features)
        return logits


def load_model(checkpoint_path, device):
    model = BiomedCLIPClassifier(num_classes=len(CLASS_NAMES))
    state = torch.load(checkpoint_path, map_location=device)
    # support both raw state_dict and {"model_state_dict": ...} style checkpoints
    state_dict = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------
# 2. Grad-CAM for a ViT trunk (timm-style blocks inside open_clip's visual)
# --------------------------------------------------------------------------
class ViTGradCAM:
    """
    Grad-CAM adapted for Vision Transformers.

    Hooks the output of the LAST transformer block (pre final norm/pool),
    which is a sequence of tokens [B, N, C] = [CLS/prefix tokens] + [patch tokens].
    Gradients of the target class score w.r.t. this sequence are used to
    weight the patch-token activations, exactly like Grad-CAM does for the
    last conv feature map in a CNN.
    """

    def __init__(self, model: nn.Module, target_block: nn.Module, num_prefix_tokens: int = 1):
        self.model = model
        self.target_block = target_block
        self.num_prefix_tokens = num_prefix_tokens

        self.activations = None
        self.gradients = None

        self._fwd_handle = target_block.register_forward_hook(self._forward_hook)
        # register_full_backward_hook (NOT the deprecated register_backward_hook)
        self._bwd_handle = target_block.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        # output: [B, N, C]  (keep the graph alive — do NOT .detach() here for grad flow,
        # but we only need the *values*, so store a detached copy for later math)
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        # grad_output[0]: [B, N, C] gradient of loss/score w.r.t. block output
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    @torch.enable_grad()
    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        input_tensor: [1, 3, H, W], already preprocessed. Must NOT be created
        inside a torch.no_grad() block.
        """
        self.model.zero_grad(set_to_none=True)
        input_tensor = input_tensor.clone().requires_grad_(True)

        logits = self.model(input_tensor)  # [1, num_classes]
        probs = F.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[:, class_idx].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Hooks did not capture activations/gradients. "
                "Make sure the forward pass is NOT wrapped in torch.no_grad(), "
                "and that target_block is a real submodule of model.visual."
            )

        activations = self.activations  # [1, N, C]
        gradients = self.gradients      # [1, N, C]

        # Drop CLS / prefix tokens — keep only patch tokens (the spatial grid)
        patch_act = activations[:, self.num_prefix_tokens:, :]   # [1, N_patches, C]
        patch_grad = gradients[:, self.num_prefix_tokens:, :]    # [1, N_patches, C]

        # Global-average-pool the gradient over the patch dimension -> per-channel weight
        weights = patch_grad.mean(dim=1)  # [1, C]

        # Weighted sum over channels -> per-patch importance score
        cam = (weights.unsqueeze(1) * patch_act).sum(dim=-1)  # [1, N_patches]
        cam = F.relu(cam).squeeze(0)  # [N_patches]

        n_patches = cam.shape[0]
        grid = int(round(n_patches ** 0.5))
        if grid * grid != n_patches:
            raise RuntimeError(
                f"Patch token count ({n_patches}) is not a perfect square "
                f"(got grid={grid}). Check num_prefix_tokens."
            )

        cam = cam.reshape(grid, grid).cpu().numpy().astype(np.float32)

        # Normalize to [0, 1]
        cam -= cam.min()
        max_val = cam.max()
        if max_val > 1e-8:
            cam /= max_val
        # else: truly flat attention map for this image/class — leave as zeros
        # (rare, but no longer silently caused by a broken hook)

        return cam, class_idx, probs.detach().cpu().numpy()[0]


# --------------------------------------------------------------------------
# 3. Preprocessing + overlay utilities
# --------------------------------------------------------------------------
def preprocess_image(image_path, preprocess_fn, device):
    pil_img = Image.open(image_path).convert("RGB")
    tensor = preprocess_fn(pil_img).unsqueeze(0).to(device)
    return pil_img, tensor


def overlay_cam_on_image(cam: np.ndarray, pil_img: Image.Image, alpha: float = 0.45):
    """Resize CAM to the original image size and overlay as a JET heatmap."""
    orig_np = np.array(pil_img.convert("RGB"))
    h, w = orig_np.shape[:2]

    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0, 1)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap + (1 - alpha) * orig_np).astype(np.uint8)
    return overlay, heatmap


# --------------------------------------------------------------------------
# 4. End-to-end pipeline
# --------------------------------------------------------------------------
def run_gradcam(image_path, checkpoint_path, out_dir, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)

    model = load_model(checkpoint_path, device)

    # Target: last transformer block of the ViT trunk inside open_clip's visual tower.
    # open_clip's TimmModel wraps a timm VisionTransformer as `model.visual.trunk`.
    target_block = model.visual.trunk.blocks[-1]

    # timm ViT: num_prefix_tokens is normally 1 (CLS token). Some configs use
    # cls + register tokens; read it from the trunk if available, else default to 1.
    num_prefix_tokens = getattr(model.visual.trunk, "num_prefix_tokens", 1)

    cam_engine = ViTGradCAM(model, target_block, num_prefix_tokens=num_prefix_tokens)

    try:
        pil_img, input_tensor = preprocess_image(image_path, model.preprocess, device)
        cam, class_idx, probs = cam_engine.generate(input_tensor)
    finally:
        cam_engine.remove_hooks()

    pred_label = CLASS_NAMES[class_idx]
    confidence = float(probs[class_idx]) * 100.0

    print(f"CAM Min: {cam.min():.4f}  CAM Max: {cam.max():.4f}")
    print(f"Prediction: {pred_label}  Confidence: {confidence:.2f}%")

    overlay, heatmap = overlay_cam_on_image(cam, pil_img)

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    overlay_path = os.path.join(out_dir, f"{base_name}_gradcam_overlay.png")
    heatmap_path = os.path.join(out_dir, f"{base_name}_gradcam_heatmap.png")

    Image.fromarray(overlay).save(overlay_path)
    Image.fromarray(heatmap).save(heatmap_path)

    print(f"Saved overlay: {overlay_path}")
    print(f"Saved heatmap: {heatmap_path}")

    return {
        "prediction": pred_label,
        "confidence": confidence,
        "cam_min": float(cam.min()),
        "cam_max": float(cam.max()),
        "overlay_path": overlay_path,
        "heatmap_path": heatmap_path,
    }


# --------------------------------------------------------------------------
# 5. CLI entry point
# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grad-CAM for BiomedCLIP TB classifier")
    parser.add_argument("--image", required=True, help="Path to chest X-ray image")
    parser.add_argument(
        "--checkpoint",
        default="outputs/checkpoints/best_biomedclip_tb.pth",
        help="Path to trained checkpoint",
    )
    parser.add_argument("--out_dir", default="outputs/gradcam", help="Directory to save results")
    args = parser.parse_args()

    run_gradcam(args.image, args.checkpoint, args.out_dir)
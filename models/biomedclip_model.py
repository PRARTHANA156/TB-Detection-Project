"""
biomedclip_model.py
--------------------
STEP 2 - Foundation model.

Loads the pretrained BiomedCLIP vision encoder (ViT-B/16, trained by
Microsoft on the PMC-15M biomedical image-text corpus) via `open_clip`,
freezes the early transformer blocks, fine-tunes only the last few blocks,
and attaches a new binary classification head on top of the pooled visual
embedding.

    0 -> Normal
    1 -> Tuberculosis

Install:
    pip install open_clip_torch
"""

import sys
import os
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import BIOMEDCLIP_HF_ID, NUM_CLASSES, UNFREEZE_LAST_N_BLOCKS


class BiomedCLIPClassifier(nn.Module):
    """
    Wraps BiomedCLIP's visual tower + a custom classification head.

    Forward pass:
        image -> BiomedCLIP visual encoder -> pooled embedding -> MLP head -> logits
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 unfreeze_last_n: int = UNFREEZE_LAST_N_BLOCKS,
                 dropout: float = 0.3):
        super().__init__()

        import open_clip  # imported lazily so the rest of the repo works
        # without open_clip installed (e.g. for unit-testing other modules)

        model, _, preprocess = open_clip.create_model_and_transforms(BIOMEDCLIP_HF_ID)
        self.visual = model.visual          # BiomedCLIP's ViT-B/16 visual encoder
        self.preprocess = preprocess        # reference transform (for documentation)
        embed_dim = self._infer_embed_dim()

        # ---- Transfer learning: freeze everything first ----
        for param in self.visual.parameters():
            param.requires_grad = False

        # ---- Unfreeze only the last N transformer blocks ----
        self._unfreeze_last_n_blocks(unfreeze_last_n)

        # ---- Custom binary classification head ----
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def _infer_embed_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feat = self.visual(dummy)
        return feat.shape[-1]

    def find_vit_blocks(self):
        """
        Version-agnostic locator for the ViT's transformer block list.

        Different open_clip releases (and different underlying backends —
        timm-wrapped ViT vs. open_clip's own CLIP ViT) expose the block
        list under different attribute paths. Rather than hard-coding one
        path, we try the known common ones first, then fall back to a
        recursive search for any nn.ModuleList whose children look like
        transformer blocks (i.e. have an `attn`/`attention` submodule).

        Returns the nn.ModuleList/Sequential of blocks, in forward order
        (index 0 = earliest block, index -1 = last block before the
        final norm/pool).
        """
        candidates = [
            lambda: self.visual.trunk.blocks,        # timm-wrapped ViT (open_clip TimmModel)
            lambda: self.visual.transformer.resblocks,  # open_clip's native CLIP ViT
            lambda: self.visual.blocks,               # plain timm ViT, no wrapper
        ]
        for get_blocks in candidates:
            try:
                blocks = get_blocks()
                if blocks is not None and len(blocks) > 0:
                    return blocks
            except AttributeError:
                continue

        # Last resort: recursively scan every submodule for a ModuleList
        # whose elements each contain an attention layer.
        for name, module in self.visual.named_modules():
            if isinstance(module, (nn.ModuleList, nn.Sequential)) and len(module) > 1:
                first_child = module[0]
                child_names = dict(first_child.named_modules()).keys()
                if any("attn" in n or "attention" in n for n in child_names):
                    return module

        raise RuntimeError(
            "Could not locate the ViT transformer block list on this "
            "open_clip version. Run `print(self.visual)` to inspect the "
            "module tree and update find_vit_blocks() accordingly."
        )

    def _unfreeze_last_n_blocks(self, n: int):
        """
        Unfreezes the last `n` transformer blocks of the visual encoder
        (plus the final norm layer, if present) so fine-tuning only
        touches the highest-level, most task-specific features.
        """
        try:
            blocks = self.find_vit_blocks()
        except RuntimeError as e:
            print(f"[WARN] {e}\nLeaving entire visual encoder frozen except head.")
            return

        total = len(blocks)
        n = min(n, total)
        for block in blocks[total - n:]:
            for param in block.parameters():
                param.requires_grad = True

        # also unfreeze the final normalization layer, if present
        for attr in ["norm", "ln_post", "head"]:
            layer = getattr(self.visual.trunk, attr, None) if hasattr(self.visual, "trunk") else None
            if layer is not None:
                for param in layer.parameters():
                    param.requires_grad = True

        print(f"[INFO] Unfroze last {n}/{total} visual transformer blocks for fine-tuning.")

    def forward(self, x):
        features = self.visual(x)          # (B, embed_dim) pooled embedding
        logits = self.classifier(features)  # (B, num_classes)
        return logits

    def get_target_layer(self, block_offset: int = -2):
        """
        Returns the transformer block to hook for Grad-CAM.

        IMPORTANT: this is deliberately NOT the last block (index -1).
        BiomedCLIP's visual tower pools by taking only the CLS token after
        the *final* block, so nothing downstream ever reads that final
        block's patch-token outputs — PyTorch correctly assigns them zero
        gradient, which produces an all-zero, uninformative CAM.

        The second-to-last block (index -2, the default) is the right
        target: its output (all patch tokens) is exactly what the last
        block's self-attention reads to build the CLS token that IS used
        downstream, so gradients flow back to every patch position there.

        Args:
            block_offset: which block to hook, as a negative index from
                the end (-2 = second-to-last, the default and generally
                correct choice; -3, -4, ... are exposed for the automatic
                fallback search in GradCAM if -2 ever proves degenerate).
        """
        blocks = self.find_vit_blocks()
        return blocks[block_offset]

    def get_all_vit_blocks(self):
        """Exposes the full block list (used by GradCAM's fallback search)."""
        return self.find_vit_blocks()


def build_model(device):
    model = BiomedCLIPClassifier()
    model.to(device)
    return model


if __name__ == "__main__":
    # Quick sanity check (requires open_clip_torch + internet access to
    # download weights from the HF Hub the first time it is run).
    from utils.config import DEVICE
    m = build_model(DEVICE)
    dummy = torch.randn(2, 3, 224, 224).to(DEVICE)
    out = m(dummy)
    print("Output shape:", out.shape)  # expected: (2, 2)

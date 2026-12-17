"""
dataset.py
----------
STEP 1 (part C) - PyTorch Dataset + augmentation/transform pipelines for the
TB chest X-ray classification task, sized for BiomedCLIP's visual encoder.

Uses:
    torchvision.transforms  -> resize / normalize / augment
    OpenCV + Pillow         -> robust image loading
"""

import os
import sys
from glob import glob

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import IMAGE_SIZE, NORM_MEAN, NORM_STD, CLASS_NAMES


def get_train_transforms(image_size: int = IMAGE_SIZE):
    """Training-time augmentation pipeline (STEP 1 requirement)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(degrees=10),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.1),
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),  # random crop
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


def get_eval_transforms(image_size: int = IMAGE_SIZE):
    """Deterministic pipeline used for validation / test / inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


class TBChestXrayDataset(Dataset):
    """
    Loads chest X-ray images from a class-organized directory:

        root/
          Normal/*.png
          Tuberculosis/*.png

    Returns (image_tensor, label, filepath).
    """

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # list of (filepath, label)

        for label_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for f in glob(os.path.join(class_dir, "*.png")):
                self.samples.append((f, label_idx))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {root_dir}. "
                                f"Did you run organize_dataset.py and split_dataset.py?")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: str) -> Image.Image:
        # Read with OpenCV (handles some malformed 16-bit / grayscale PNGs
        # from the Shenzhen/Montgomery sets better than PIL alone), then
        # hand off to PIL for the torchvision transform pipeline.
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # fallback to PIL directly
            return Image.open(path).convert("RGB")
        img = cv2.equalizeHist(img)  # mild contrast normalization for CXR
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(img_rgb)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = self._load_image(path)
        if self.transform:
            image = self.transform(image)
        return image, label, path


def build_dataloaders(train_dir, val_dir, test_dir, batch_size, num_workers=2):
    from torch.utils.data import DataLoader

    train_ds = TBChestXrayDataset(train_dir, transform=get_train_transforms())
    val_ds = TBChestXrayDataset(val_dir, transform=get_eval_transforms())
    test_ds = TBChestXrayDataset(test_dir, transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False)

    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds

"""
config.py
----------
Central configuration for the TB Detection project.
Edit paths here once — every other module imports from this file.
"""

import os
import torch

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Kaggle dataset: "Chest Xray Masks and Labels" (Shenzhen + Montgomery)
# https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels
#
# After downloading + unzipping, point RAW_DATA_DIR to the folder that
# contains "CXR_png" (images) and "masks" (lung masks) subfolders.
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw")
IMAGES_DIR = os.path.join(RAW_DATA_DIR, "CXR_png")
MASKS_DIR = os.path.join(RAW_DATA_DIR, "masks")

# Where the cleaned / split dataset (train/val/test folders) will be written
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "processed")
TRAIN_DIR = os.path.join(PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(PROCESSED_DATA_DIR, "val")
TEST_DIR = os.path.join(PROCESSED_DATA_DIR, "test")

OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")
GRADCAM_DIR = os.path.join(OUTPUTS_DIR, "gradcam")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")

for d in [PROCESSED_DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, OUTPUTS_DIR,
          CHECKPOINT_DIR, PLOTS_DIR, GRADCAM_DIR, REPORTS_DIR, METRICS_DIR]:
    os.makedirs(d, exist_ok=True)

BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_biomedclip_tb.pth")

# ------------------------------------------------------------------
# CLASS LABELS
# ------------------------------------------------------------------
CLASS_NAMES = ["Normal", "Tuberculosis"]  # index 0 -> Normal, 1 -> TB
NUM_CLASSES = 2

# ------------------------------------------------------------------
# DATA SPLIT
# ------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ------------------------------------------------------------------
# BIOMEDCLIP / MODEL SETTINGS
# ------------------------------------------------------------------
# BiomedCLIP (PubMedBERT + ViT-B/16, trained by Microsoft) hosted on HF Hub
BIOMEDCLIP_HF_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
IMAGE_SIZE = 224  # BiomedCLIP ViT-B/16 native input resolution

# Number of trailing transformer blocks of the visual encoder to unfreeze
UNFREEZE_LAST_N_BLOCKS = 2

# ------------------------------------------------------------------
# TRAINING HYPERPARAMETERS
# ------------------------------------------------------------------
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 6
NUM_WORKERS = 2


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet-style normalization used by BiomedCLIP's visual tower
NORM_MEAN = (0.48145466, 0.4578275, 0.40821073)
NORM_STD = (0.26862954, 0.26130258, 0.27577711)

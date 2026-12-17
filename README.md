# An Explainable Foundation Model-Based Framework for Automated Tuberculosis Detection from Chest X-ray Images

An end-to-end, explainable AI system for TB screening from chest X-rays, built
around the **BiomedCLIP** biomedical foundation model instead of traditional
handcrafted-feature pipelines. Includes training, evaluation, Grad-CAM
explainability, automatic report generation, and a Streamlit web app.

> ⚠️ Disclaimer: This is a research / academic screening tool. It is
> not a certified diagnostic device and must never replace evaluation by
> a qualified radiologist or pulmonologist.

---

## 1. Project Structure

```
TB_Detection_Project/
│
├── dataset/
│   ├── raw/                # place the downloaded Kaggle dataset here
│   │   ├── CXR_png/        # all X-ray images (Shenzhen + Montgomery)
│   │   └── masks/          # lung segmentation masks (optional, not required)
│   ├── organized/          # auto-generated: Normal/ and Tuberculosis/ folders
│   └── processed/          # auto-generated: train/ val/ test/ splits
│
├── preprocessing/
│   ├── organize_dataset.py # Step 1a - sorts raw images into class folders
│   ├── split_dataset.py    # Step 1b - stratified 70/15/15 split
│   └── dataset.py          # Step 1c - PyTorch Dataset + augmentations
│
├── models/
│   └── biomedclip_model.py # Step 2  - BiomedCLIP + custom classifier head
│
├── training/
│   └── train.py            # Step 3  - training loop, early stopping, plots
│
├── evaluation/
│   └── evaluate.py         # Step 4  - metrics, confusion matrix, ROC curve
│
├── gradcam/
│   └── gradcam.py          # Step 5  - Grad-CAM heatmaps for ViT
│
├── report_generator/
│   └── report_generator.py # Step 7  - automatic medical report (.txt/.pdf)
│
├── streamlit_app/
│   └── app.py               # Step 8  - web application
│
├── utils/
│   ├── config.py            # all paths & hyperparameters in one place
│   ├── utils.py              # seeding, early stopping, helpers
│   └── inference.py          # shared single-image inference helper
│
├── outputs/                  # auto-generated: checkpoints, plots, reports, metrics
├── run_pipeline.py           # convenience script chaining Steps 1-4
├── requirements.txt
└── README.md
```

---

## 2. Installation Guide

```bash
# 1. Clone / unzip the project, then create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# Note: on the first run, open_clip will download the BiomedCLIP weights
# from the Hugging Face Hub (requires internet access).
```

**Requirements:** Python ≥ 3.9, a CUDA-capable GPU is strongly recommended
for training (the model will fall back to CPU automatically, but training
will be slow).

---

## 3. Dataset Setup

1. Download **Chest Xray Masks and Labels**
   (Shenzhen + Montgomery datasets) from Kaggle:
   `https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels`
2. Unzip it and place the contents so that this path exists:
   ```
   dataset/raw/CXR_png/CHNCXR_0001_0.png
   dataset/raw/CXR_png/MCUCXR_0001_0.png
   ...
   ```
   The **label is embedded in the filename**: a `_0` suffix means Normal, a
   `_1` suffix means Tuberculosis (this is how both the Shenzhen and
   Montgomery sets are labeled in the raw Kaggle release).

---

## 4. Project Workflow

```
Raw Kaggle images (CXR_png)
        │
        ▼
[Step 1a] organize_dataset.py   ── remove corrupted files, sort by label
        │
        ▼
[Step 1b] split_dataset.py      ── stratified 70% / 15% / 15% split
        │
        ▼
[Step 1c] dataset.py            ── resize to 224×224, normalize, augment
        │
        ▼
[Step 2]  biomedclip_model.py   ── load pretrained BiomedCLIP ViT-B/16,
                                    freeze early layers, unfreeze last N
                                    blocks, attach binary classifier head
        │
        ▼
[Step 3]  train.py              ── CrossEntropyLoss + AdamW + LR scheduler +
                                    early stopping, saves best checkpoint,
                                    plots loss/accuracy curves
        │
        ▼
[Step 4]  evaluate.py           ── Accuracy / Precision / Recall / F1 /
                                    ROC-AUC, confusion matrix, ROC curve
        │
        ▼
[Step 5]  gradcam.py            ── Grad-CAM heatmap over lung regions
        │
        ▼
[Step 6]  (built into gradcam/inference) ── prediction confidence score
        │
        ▼
[Step 7]  report_generator.py   ── automatic AI medical report (.txt/.pdf)
        │
        ▼
[Step 8]  streamlit_app/app.py  ── upload → predict → heatmap → report → download
```

### Run the full training + evaluation pipeline
```bash
python run_pipeline.py
# or run individual stages:
python run_pipeline.py --steps organize split
python run_pipeline.py --steps train evaluate
```

### Run Grad-CAM on a single image
```bash
python gradcam/gradcam.py --image dataset/processed/test/Tuberculosis/CHNCXR_0327_1.png
```

### Launch the web application
```bash
streamlit run streamlit_app/app.py
```

---

## 5. Model Architecture Summary

| Component | Detail |
|---|---|
| Foundation model | BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) via `open_clip` |
| Visual backbone | ViT-B/16, pretrained on PMC-15M biomedical image–text pairs |
| Transfer learning | All visual-encoder weights frozen except the last `UNFREEZE_LAST_N_BLOCKS` transformer blocks (default: 2) |
| Classification head | `LayerNorm → Linear(embed_dim, 256) → GELU → Dropout(0.3) → Linear(256, 2)` |
| Input resolution | 224 × 224 (BiomedCLIP ViT-B/16 default) |
| Loss | CrossEntropyLoss |
| Optimizer | AdamW (lr = 1e-4, weight_decay = 1e-4) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2, on val loss) |
| Early stopping | patience = 6 epochs on val loss |
| Explainability | Grad-CAM adapted for ViT patch tokens (last transformer block) |

### Architecture Diagram (text form)

```
                 ┌─────────────────────────────┐
Chest X-ray  ──▶ │  BiomedCLIP Visual Encoder   │
(224×224×3)      │  (ViT-B/16, mostly frozen,   │──▶ pooled embedding (D)
                 │   last N blocks fine-tuned)  │
                 └─────────────────────────────┘
                                │
                                ▼
                 ┌─────────────────────────────┐
                 │ LayerNorm → Linear(D,256)    │
                 │ → GELU → Dropout → Linear(2) │──▶ logits [Normal, TB]
                 └─────────────────────────────┘
                                │
                    ┌───────────┴────────────┐
                    ▼                         ▼
              Softmax → confidence     Grad-CAM on last
                                        transformer block
                                        → heatmap overlay
                                                │
                                                ▼
                                     Automatic medical report
                                     (prediction, confidence,
                                      region, explanation,
                                      recommendation)
```

---

## 6. Notes for Publication / Thesis Write-up

- Report **all** metrics from `outputs/metrics/test_metrics.json` and
  `classification_report.txt`, plus the confusion matrix and ROC curve
  images from `outputs/plots/`.
- Document the exact `UNFREEZE_LAST_N_BLOCKS`, learning rate, batch size,
  and number of epochs actually used (see `utils/config.py`), since these
  directly affect reproducibility.
- Since the Shenzhen + Montgomery datasets are class-imbalanced by lung
  (see the base paper's discussion of bilateral/unilateral TB cases),
  consider reporting sensitivity/specificity separately, and discuss any
  class-imbalance handling (e.g., class weighting in `CrossEntropyLoss`,
  or oversampling) if you add it.
- Cite the original dataset sources (Jaeger et al., Candemir et al.) and
  the BiomedCLIP paper (Zhang et al.) in your related-work / methods section.

## 7. Limitations

- Grad-CAM for ViTs is an approximation (patch-token gradients reshaped to
  a spatial grid); it is a useful visual aid but should be interpreted
  qualitatively, not as pixel-precise localization.
- The "Affected Region" field in the automatic report is a coarse heuristic
  based on Grad-CAM intensity per lung third/half, not a validated
  anatomical segmentation.
- Model performance depends heavily on dataset size/balance; the Shenzhen +
  Montgomery combined set is relatively small (~700 images) for foundation-
  model fine-tuning — consider data augmentation intensity and/or additional
  public TB datasets if accuracy is insufficient.

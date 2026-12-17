"""
evaluate.py
-----------
STEP 4 - Model evaluation on the held-out test set.

Computes:
    Accuracy, Precision, Recall, F1-score, ROC-AUC
    Confusion Matrix, Classification Report, ROC Curve

Usage:
    python evaluation/evaluate.py
"""

import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, BATCH_SIZE, NUM_WORKERS, DEVICE,
    BEST_MODEL_PATH, CLASS_NAMES, PLOTS_DIR, METRICS_DIR
)
from preprocessing.dataset import build_dataloaders
from models.biomedclip_model import build_model


@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    all_labels, all_preds, all_probs, all_paths = [], [], [], []

    for images, labels, paths in loader:
        images = images.to(DEVICE)
        logits = model(images)
        probs = F.softmax(logits, dim=1)[:, 1]  # probability of TB (class 1)
        preds = logits.argmax(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
        all_paths.extend(paths)

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), all_paths


def evaluate():
    _, _, test_loader, _, _, test_ds = build_dataloaders(
        TRAIN_DIR, VAL_DIR, TEST_DIR, BATCH_SIZE, NUM_WORKERS
    )
    print(f"[INFO] Test samples: {len(test_ds)}")

    model = build_model(DEVICE)
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[INFO] Loaded best checkpoint from epoch {checkpoint['epoch']}")

    y_true, y_pred, y_prob, _ = get_predictions(model, test_loader)

    # ---- Core metrics ----
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)

    metrics = {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1_score": f1, "roc_auc": auc
    }

    print("\n===== Test Set Metrics =====")
    for k, v in metrics.items():
        print(f"{k:>10s}: {v:.4f}")

    # ---- Classification report ----
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print("\n" + report)

    # ---- Confusion matrix ----
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix - TB Detection")
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- ROC curve ----
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - TB Detection")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Save everything to disk ----
    with open(os.path.join(METRICS_DIR, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(METRICS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    np.savetxt(os.path.join(METRICS_DIR, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")

    print(f"\n[INFO] Metrics, confusion matrix, and ROC curve saved to "
          f"{METRICS_DIR} and {PLOTS_DIR}")

    return metrics


if __name__ == "__main__":
    evaluate()

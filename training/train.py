"""
train.py
--------
STEP 3 - Model training.

    Loss:       CrossEntropyLoss
    Optimizer:  AdamW
    Scheduler:  ReduceLROnPlateau (on validation loss)
    Early stopping on validation loss
    Saves the best-performing checkpoint automatically
    Plots training/validation loss & accuracy curves

Usage:
    python training/train.py
"""

import os
import sys
import time
import json

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE,
    WEIGHT_DECAY, EARLY_STOPPING_PATIENCE, NUM_WORKERS, DEVICE,
    BEST_MODEL_PATH, PLOTS_DIR, METRICS_DIR
)
from utils.utils import set_seed, EarlyStopping, count_trainable_params
from preprocessing.dataset import build_dataloaders
from models.biomedclip_model import build_model


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over `loader`. If `optimizer` is given, trains; else evaluates."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    torch.set_grad_enabled(is_train)

    for images, labels, _ in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        if is_train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    torch.set_grad_enabled(True)
    return total_loss / total, correct / total


def plot_history(history, out_dir=PLOTS_DIR):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training vs Validation Loss")
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Training vs Validation Accuracy")
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(out_dir, "accuracy_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Training curves saved to {out_dir}")


def main():
    set_seed(42)
    print(f"[INFO] Using device: {DEVICE}")

    train_loader, val_loader, _, train_ds, val_ds, _ = build_dataloaders(
        TRAIN_DIR, VAL_DIR, TEST_DIR, BATCH_SIZE, NUM_WORKERS
    )
    print(f"[INFO] Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    model = build_model(DEVICE)
    print(f"[INFO] Trainable parameters: {count_trainable_params(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                       lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopper = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        dt = time.time() - t0
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {dt:.1f}s")

        # ---- Save best model automatically ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, BEST_MODEL_PATH)
            print(f"  -> New best model saved (val_loss={val_loss:.4f}) at {BEST_MODEL_PATH}")

        # ---- Early stopping ----
        if early_stopper.step(val_loss):
            print(f"[INFO] Early stopping triggered after epoch {epoch}.")
            break

    plot_history(history)

    with open(os.path.join(METRICS_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print("[INFO] Training complete.")


if __name__ == "__main__":
    main()

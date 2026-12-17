"""
fig4_lr_validation.py
----------------------
Generates Fig. 4: Validation performance at the single trained learning rate (1e-4).

HONESTY NOTE: This is deliberately NOT a learning-rate sweep chart. A sweep would
require training multiple models at different learning rates, which was not done
for this project. This figure instead plots the single real (LR, validation
metric) point that was actually produced by training, on a log-scale LR axis,
with the single point clearly annotated as the only configuration evaluated.

Run from your project root (same folder as outputs/):
    python fig_scripts/fig4_lr_validation.py

Edit VAL_LOSS and VAL_ACC below if your own numbers differ from what is used here
(current values come from your training_history.json at epoch 4, the best
checkpoint: val_loss=0.3776, val_acc=0.8487).
"""

import os
import matplotlib.pyplot as plt

# ---- Your actual, verified values (edit if your run differs) ----
LEARNING_RATE = 1e-4
VAL_LOSS_AT_BEST_EPOCH = 0.3776     # from training_history.json, epoch 4
VAL_ACC_AT_BEST_EPOCH = 0.8487      # from training_history.json, epoch 4 (84.87%)

OUT_DIR = "outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

# --- Panel 1: validation loss at the single tested LR ---
ax1.set_xscale("log")
ax1.scatter([LEARNING_RATE], [VAL_LOSS_AT_BEST_EPOCH], s=140, color="#B33A3A", zorder=3,
            label="Trained configuration")
ax1.annotate(f"LR={LEARNING_RATE:.0e}\nval_loss={VAL_LOSS_AT_BEST_EPOCH:.4f}",
             (LEARNING_RATE, VAL_LOSS_AT_BEST_EPOCH),
             textcoords="offset points", xytext=(15, 10), fontsize=9)
ax1.set_xlabel("Learning rate (log scale)")
ax1.set_ylabel("Validation loss (best epoch)")
ax1.set_title("(a) Validation loss")
ax1.set_xlim(1e-6, 1e-1)
ax1.grid(alpha=0.3, which="both")
ax1.legend(loc="upper right", fontsize=8)

# --- Panel 2: validation accuracy at the single tested LR ---
ax2.set_xscale("log")
ax2.scatter([LEARNING_RATE], [VAL_ACC_AT_BEST_EPOCH * 100], s=140, color="#2F8F4E", zorder=3,
            label="Trained configuration")
ax2.annotate(f"LR={LEARNING_RATE:.0e}\nval_acc={VAL_ACC_AT_BEST_EPOCH*100:.2f}%",
             (LEARNING_RATE, VAL_ACC_AT_BEST_EPOCH * 100),
             textcoords="offset points", xytext=(15, -15), fontsize=9)
ax2.set_xlabel("Learning rate (log scale)")
ax2.set_ylabel("Validation accuracy (%)")
ax2.set_title("(b) Validation accuracy")
ax2.set_xlim(1e-6, 1e-1)
ax2.set_ylim(0, 100)
ax2.grid(alpha=0.3, which="both")
ax2.legend(loc="lower right", fontsize=8)

fig.suptitle("Fig. 4. Validation performance at the single trained learning rate (1x10^-4).\n"
             "No learning-rate sweep was performed; only this configuration was trained.",
             fontsize=9.5, y=1.02)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "fig4_lr_validation.png")
plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
print(f"Saved: {out_path}")
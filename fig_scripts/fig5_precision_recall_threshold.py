"""
fig5_precision_recall_threshold.py
------------------------------------
Generates Fig. 5: Test precision and recall at the evaluated 0.5 threshold.

HONESTY NOTE: This is deliberately NOT a precision/recall-vs-threshold curve.
A real curve requires the continuous per-image predicted TB probability for
every test image, swept across many threshold values -- data this script does
not assume you have exported yet (see the optional "real curve" section below
if you want to generate the actual curve instead of just the single point).
This script instead plots the single real (threshold, precision, recall) point
produced by your actual evaluation run at the default 0.5 decision threshold,
clearly labeled as the only threshold evaluated.

Run from your project root:
    python fig_scripts/fig5_precision_recall_threshold.py
"""

import os
import matplotlib.pyplot as plt

# ---- Your actual, verified test-set values at threshold = 0.5 ----
THRESHOLD = 0.5
PRECISION = 0.9444   # 94.44%, from test_metrics.json
RECALL = 0.8500       # 85.00%, from test_metrics.json

OUT_DIR = "outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

fig, ax = plt.subplots(figsize=(6.5, 4.5))

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.axvline(THRESHOLD, color="#999999", linestyle="--", linewidth=1, label="Evaluated threshold (0.5)")

ax.scatter([THRESHOLD], [PRECISION], s=160, color="#2E5C8A", zorder=3, label=f"Precision = {PRECISION*100:.2f}%")
ax.scatter([THRESHOLD], [RECALL], s=160, color="#B7791F", zorder=3, marker="^", label=f"Recall = {RECALL*100:.2f}%")

ax.annotate(f"{PRECISION*100:.2f}%", (THRESHOLD, PRECISION), textcoords="offset points",
            xytext=(12, 5), fontsize=9, color="#2E5C8A")
ax.annotate(f"{RECALL*100:.2f}%", (THRESHOLD, RECALL), textcoords="offset points",
            xytext=(12, -12), fontsize=9, color="#B7791F")

ax.set_xlabel("Classification threshold (TB probability cutoff)")
ax.set_ylabel("Score")

ax.grid(alpha=0.3)
ax.legend(loc="lower center", fontsize=8.5)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "fig5_precision_recall_threshold.png")
plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
print(f"Saved: {out_path}")


# =============================================================================
# OPTIONAL: generate the REAL precision/recall-vs-threshold CURVE instead
# =============================================================================
# If you'd rather have the actual curve (not just one point), you need the
# continuous predicted TB probability for every test image. If your
# evaluate.py doesn't already save these, add this snippet to it:
#
#   import numpy as np
#   np.save("outputs/metrics/test_probs.npy", all_probs)   # shape (N,), TB-class prob
#   np.save("outputs/metrics/test_labels.npy", all_labels) # shape (N,), 0/1 true labels
#
# Then run this separately to build the real curve:
#
#   import numpy as np
#   from sklearn.metrics import precision_recall_curve
#   import matplotlib.pyplot as plt
#
#   probs = np.load("outputs/metrics/test_probs.npy")
#   labels = np.load("outputs/metrics/test_labels.npy")
#   precision, recall, thresholds = precision_recall_curve(labels, probs)
#
#   plt.plot(thresholds, precision[:-1], label="Precision")
#   plt.plot(thresholds, recall[:-1], label="Recall")
#   plt.axvline(0.5, color="gray", linestyle="--", label="Default threshold (0.5)")
#   plt.xlabel("Classification threshold")
#   plt.ylabel("Score")
#   plt.legend()
#   plt.savefig("outputs/plots/fig5_real_pr_curve.png", dpi=220, bbox_inches="tight")
#
# This is the version to use if you want a genuine, non-placeholder curve.
"""Render portfolio charts from the recorded experiment summary."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main():
    report = json.loads((REPORTS / "experiment.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    matrix = np.array(report["metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.8, 3.7), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=18,
                color="white" if value > matrix.max() / 2 else "#17324d")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["NORMAL", "PNEUMONIA"],
           yticklabels=["NORMAL", "PNEUMONIA"], xlabel="Predicted label",
           ylabel="Actual label", title="Held-out confusion matrix · 624 images")
    fig.savefig(REPORTS / "confusion_matrix.svg")
    plt.close(fig)

    epochs = report["epochs"]
    x = [row["epoch"] for row in epochs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(x, [r[metric] for r in epochs], "o-", color="#1677a5", label="Training")
        ax.plot(x, [r["val_" + metric] for r in epochs], "s-", color="#d97706", label="Validation")
        ax.axvline(report["selected_epoch"], color="#64748b", linestyle=":", label="Selected epoch")
        ax.set(title=metric.title(), xlabel="Epoch", xticks=x)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylim(0, 1.05)
    fig.suptitle("Training history · rounded Keras log values")
    fig.savefig(REPORTS / "training_curves.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()

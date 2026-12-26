"""Evaluate a fixed checkpoint on the held-out test split."""
import json
from pathlib import Path

import numpy as np

from .config import CLASSES
from .data_loader import scan_dataset
from .preprocessing import make_dataset


def evaluate(data_dir, model_path, output_dir, batch_size=32):
    """Write actual test metrics and plots to a new directory."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import tensorflow as tf
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, classification_report, roc_curve, roc_auc_score)

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records = scan_dataset(data_dir)
    ds = make_dataset(records, "test", batch_size)
    model = tf.keras.models.load_model(model_path)
    probabilities, labels = [], []
    for images, targets in ds:
        probabilities.extend(model(images, training=False).numpy().ravel())
        labels.extend(targets.numpy().ravel())
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    metrics = {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(labels, predictions,
            labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots()
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES,
                yticklabels=CLASSES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)
    fpr, tpr, _ = roc_curve(labels, probabilities)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {metrics['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc.png")
    plt.close(fig)
    return metrics

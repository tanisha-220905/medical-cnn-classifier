"""Train using the original train and validation splits."""
import json
from pathlib import Path

from .data_loader import assert_no_cross_split_duplicates, scan_dataset
from .model import build_model, set_seeds
from .preprocessing import make_dataset


def plot_history(history, output_dir):
    import matplotlib.pyplot as plt
    for metric in ("accuracy", "loss"):
        fig, ax = plt.subplots()
        ax.plot(history[metric], label="Training")
        ax.plot(history["val_" + metric], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(output_dir) / f"{metric}.png")
        plt.close(fig)


def train(data_dir, run_dir, epochs=20, batch_size=32):
    """Train and save the best validation-loss checkpoint in a new run directory."""
    import tensorflow as tf
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    records = scan_dataset(data_dir)
    assert_no_cross_split_duplicates(records)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    set_seeds()
    train_ds = make_dataset(records, "train", batch_size)
    val_ds = make_dataset(records, "val", batch_size)
    model = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"),
            monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
            restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-6),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks).history
    history = {key: [float(v) for v in values] for key, values in history.items()}
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, run_dir)
    return run_dir / "best.keras"

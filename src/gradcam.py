"""Inspect convolutional activations, filters and Grad-CAM explanations."""
from pathlib import Path

import numpy as np

from .data_loader import scan_dataset
from .preprocessing import read_image


def gradcam(model, image, layer_name):
    """Compute a positive-class Grad-CAM for a single normalized image."""
    import tensorflow as tf
    target = model.get_layer(layer_name)
    # Run the Sequential layers explicitly to retain the activation tensor.
    x = tf.convert_to_tensor(image[None, ...])
    with tf.GradientTape() as tape:
        tape.watch(x)
        activation = None
        for layer in model.layers:
            x = layer(x, training=False)
            if layer is target:
                activation = x
        if activation is None:
            raise ValueError("Target layer was not reached")
        score = x[:, 0]
    gradients = tape.gradient(score, activation)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heat = tf.reduce_sum(weights * activation, axis=-1)[0]
    heat = tf.maximum(heat, 0)
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    return heat.numpy()


def visualize(data_dir, model_path, output_dir, index=0):
    """Save test image, positive-class Grad-CAM, feature maps and first filters."""
    import cv2
    import matplotlib.pyplot as plt
    import tensorflow as tf
    records = [r for r in scan_dataset(data_dir) if r["split"] == "test"]
    if not 0 <= index < len(records):
        raise IndexError(f"Test index must be between 0 and {len(records)-1}")
    image = read_image(records[index]["path"])
    model = tf.keras.models.load_model(model_path)
    convs = [layer for layer in model.layers
             if isinstance(layer, tf.keras.layers.Conv2D)]
    if not convs:
        raise ValueError("Model contains no Conv2D layers")
    heat = gradcam(model, image, convs[-1].name)
    heat = cv2.resize(heat, (image.shape[1], image.shape[0]))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(image[..., 0], cmap="gray")
    axes[1].imshow(heat, cmap="jet", vmin=0, vmax=1)
    axes[2].imshow(image[..., 0], cmap="gray")
    axes[2].imshow(heat, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    for ax, title in zip(axes, ("X-ray", "Pneumonia Grad-CAM", "Overlay")):
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "gradcam.png")
    plt.close(fig)
    intermediate = tf.keras.Model(model.inputs, convs[-1].output)
    maps = intermediate(image[None, ...], training=False).numpy()[0]
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(maps[..., i], cmap="viridis")
        ax.set_title(f"Channel {i}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_maps.png")
    plt.close(fig)
    filters = convs[0].get_weights()[0]
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(filters[:, :, 0, i], cmap="coolwarm")
        ax.set_title(f"Filter {i}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "filters.png")
    plt.close(fig)

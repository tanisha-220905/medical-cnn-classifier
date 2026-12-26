"""Prediction helpers for the educational Streamlit prototype."""
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGE_SIZE


def decode_upload(data):
    """Decode uploaded bytes using the same grayscale resize as training."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("The file could not be decoded as an image.")
    height, width = IMAGE_SIZE
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    tensor = (resized.astype(np.float32) / 255.0)[None, ..., None]
    return image, tensor


def load_checkpoint(path):
    """Load the locally supplied Keras checkpoint for inference."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 1):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if tuple(model.output_shape[1:]) != (1,):
        raise ValueError(f"Unexpected model output shape: {model.output_shape}")
    return model


def predict_score(model, tensor):
    """Return the sigmoid score for PNEUMONIA."""
    score = float(np.asarray(model(tensor, training=False)).reshape(-1)[0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("The model did not return a valid sigmoid score.")
    return score

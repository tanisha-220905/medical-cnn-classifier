"""A small CNN trained from scratch."""
import random

import numpy as np

from .config import IMAGE_SIZE, SEED


def set_seeds():
    """Seed Python, NumPy and TensorFlow."""
    import tensorflow as tf
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def build_model():
    """Build a binary classifier with training-only augmentation layers."""
    from tensorflow.keras import Sequential, layers, regularizers
    model = Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 1)),
        layers.RandomRotation(0.03, seed=SEED),
        layers.RandomZoom(0.05, seed=SEED + 1),
        layers.Conv2D(16, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4, seed=SEED + 2),
        layers.Dense(1, activation="sigmoid"),
    ], name="custom_cnn")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

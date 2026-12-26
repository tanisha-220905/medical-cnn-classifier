"""Image decoding and streaming TensorFlow input pipelines."""
import cv2
import numpy as np

from .config import IMAGE_SIZE, SEED


def read_image(path):
    """Read a grayscale image, resize and normalize to float32 in [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = IMAGE_SIZE
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return (image.astype(np.float32) / 255.0)[..., None]


def make_dataset(records, split, batch_size=32):
    """Stream images for a single split. Only training is shuffled."""
    import tensorflow as tf
    selected = [r for r in records if r["split"] == split]
    if not selected:
        raise ValueError(f"Empty split: {split}")
    paths = [str(r["path"]) for r in selected]
    labels = np.asarray([r["label"] for r in selected], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == "train":
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def decode(path, label):
        def load(value):
            return read_image(value.numpy().decode("utf-8"))
        image = tf.py_function(load, [path], tf.float32)
        image.set_shape((*IMAGE_SIZE, 1))
        return image, tf.reshape(label, (1,))

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE,
                  deterministic=True).batch(batch_size).prefetch(tf.data.AUTOTUNE)

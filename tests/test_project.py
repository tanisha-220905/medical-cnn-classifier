"""Small tests that do not require a dataset or a trained model."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from src.config import CLASSES, IMAGE_SIZE
from src.data_loader import scan_dataset, cross_split_duplicates


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for split in ("train", "val", "test"):
            for name in CLASSES:
                folder = self.root / split / name
                folder.mkdir(parents=True)
                (folder / "sample.jpg").write_bytes(f"{split}/{name}".encode())

    def test_scan_and_labels(self):
        records = scan_dataset(self.root)
        self.assertEqual(len(records), 6)
        self.assertEqual([r["label"] for r in records], [0, 1, 0, 1, 0, 1])
        self.assertEqual(cross_split_duplicates(records), [])

    def test_duplicate_detection(self):
        (self.root / "val" / "NORMAL" / "sample.jpg").write_bytes(b"train/NORMAL")
        self.assertEqual(len(cross_split_duplicates(scan_dataset(self.root))), 1)

    def test_missing_folder(self):
        (self.root / "val" / "NORMAL" / "sample.jpg").unlink()
        (self.root / "val" / "NORMAL").rmdir()
        with self.assertRaises(FileNotFoundError):
            scan_dataset(self.root)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_invalid_image(self):
        from src.preprocessing import read_image
        with self.assertRaises(ValueError):
            read_image(self.root / "train" / "NORMAL" / "sample.jpg")


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow unavailable")
class ModelTests(unittest.TestCase):
    def test_forward_and_gradcam(self):
        import numpy as np
        import tensorflow as tf
        from src.model import build_model, set_seeds
        from src.gradcam import gradcam
        set_seeds()
        model = build_model()
        image = np.zeros((*IMAGE_SIZE, 1), dtype=np.float32)
        result = model(image[None], training=False)
        self.assertEqual(tuple(result.shape), (1, 1))
        conv = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)][-1]
        heat = gradcam(model, image, conv.name)
        self.assertTrue(np.isfinite(heat).all())

    def test_dataset_shape(self):
        import cv2
        import numpy as np
        from src.preprocessing import make_dataset
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.png"
            cv2.imwrite(str(path), np.full((32, 40), 255, dtype=np.uint8))
            ds = make_dataset([{"path": path, "label": 1, "split": "val"}], "val", 1)
            images, labels = next(iter(ds))
            self.assertEqual(tuple(images.shape), (1, *IMAGE_SIZE, 1))
            self.assertEqual(tuple(labels.shape), (1, 1))
            self.assertAlmostEqual(float(images[0, 0, 0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()

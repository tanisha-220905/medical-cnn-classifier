"""Test prototype preprocessing and scoring without TensorFlow."""
import unittest

import cv2
import numpy as np

from src.inference import decode_upload, predict_score


class InferenceTests(unittest.TestCase):
    def test_decode_and_shape(self):
        image = np.full((80, 100), 128, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        original, tensor = decode_upload(encoded.tobytes())
        self.assertEqual(original.shape, (80, 100))
        self.assertEqual(tensor.shape, (1, 150, 150, 1))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 128 / 255, places=6)

    def test_invalid_upload(self):
        with self.assertRaises(ValueError):
            decode_upload(b"not an image")
        with self.assertRaises(ValueError):
            decode_upload(b"")

    def test_score(self):
        def model(tensor, training=False):
            self.assertFalse(training)
            return np.array([[0.75]], dtype=np.float32)
        self.assertAlmostEqual(predict_score(model, None), 0.75)

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            predict_score(lambda *args, **kwargs: np.array([[np.nan]]), None)


if __name__ == "__main__":
    unittest.main()

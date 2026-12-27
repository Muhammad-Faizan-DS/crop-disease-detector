"""Tests for cnn_classifier.py — uses mocked TensorFlow model."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock tensorflow before importing cnn_classifier
sys.modules["tensorflow"] = MagicMock()
sys.modules["tensorflow.keras"] = MagicMock()
sys.modules["tensorflow.keras.models"] = MagicMock()

from cnn_classifier import CLASS_NAMES, IMG_SIZE


class TestClassNames(unittest.TestCase):
    def test_class_count(self):
        self.assertEqual(len(CLASS_NAMES), 10)

    def test_sorted_alphabetically(self):
        self.assertEqual(CLASS_NAMES, sorted(CLASS_NAMES))

    def test_healthy_present(self):
        self.assertIn("healthy", CLASS_NAMES)

    def test_img_size(self):
        self.assertEqual(IMG_SIZE, 128)


class TestClassifierPredict(unittest.TestCase):
    @patch("cnn_classifier.tf")
    def setUp(self, mock_tf):
        mock_model = MagicMock()
        mock_model.input_shape = (None, 128, 128, 3)
        mock_tf.keras.models.load_model.return_value = mock_model
        self.mock_model = mock_model

        from cnn_classifier import CropDiseaseClassifier
        self.classifier = CropDiseaseClassifier.__new__(CropDiseaseClassifier)
        self.classifier.model = mock_model

    def _make_predictions(self, top_index, top_conf=0.9):
        preds = np.full(len(CLASS_NAMES), 0.01)
        preds[top_index] = top_conf
        preds = preds / preds.sum()
        return preds

    @patch("cnn_classifier.Image")
    def test_high_confidence(self, mock_pil):
        mock_img = MagicMock()
        mock_img.convert.return_value = mock_img
        mock_img.resize.return_value = mock_img
        mock_pil.open.return_value = mock_img

        import numpy as _np
        with patch("cnn_classifier.np") as mock_np:
            mock_np.array.return_value = _np.zeros((128, 128, 3))
            mock_np.expand_dims.return_value = _np.zeros((1, 128, 128, 3))
            mock_np.argsort = _np.argsort

            preds = self._make_predictions(0, 0.92)
            self.mock_model.predict.return_value = [preds]

            result = self.classifier.predict("fake.jpg")

        self.assertEqual(result["disease"], CLASS_NAMES[0])
        self.assertTrue(result["is_confident"])
        self.assertEqual(len(result["alternatives"]), 0)
        self.assertEqual(len(result["all_predictions"]), len(CLASS_NAMES))

    @patch("cnn_classifier.Image")
    def test_low_confidence_gives_alternatives(self, mock_pil):
        mock_img = MagicMock()
        mock_img.convert.return_value = mock_img
        mock_img.resize.return_value = mock_img
        mock_pil.open.return_value = mock_img

        import numpy as _np
        with patch("cnn_classifier.np") as mock_np:
            mock_np.array.return_value = _np.zeros((128, 128, 3))
            mock_np.expand_dims.return_value = _np.zeros((1, 128, 128, 3))
            mock_np.argsort = _np.argsort

            # Create predictions where top confidence is well below threshold
            preds = _np.full(len(CLASS_NAMES), 0.06)
            preds[2] = 0.40  # top prediction at 40%
            self.mock_model.predict.return_value = [preds]

            result = self.classifier.predict("fake.jpg", confidence_threshold=0.65)

        self.assertFalse(result["is_confident"])
        self.assertGreater(len(result["alternatives"]), 0)
        self.assertLessEqual(len(result["alternatives"]), 2)


class TestClassifierInit(unittest.TestCase):
    @patch("cnn_classifier.tf")
    def test_missing_model_raises(self, mock_tf):
        mock_tf.keras.models.load_model.side_effect = FileNotFoundError
        from cnn_classifier import CropDiseaseClassifier
        with self.assertRaises(FileNotFoundError):
            CropDiseaseClassifier(model_path="/nonexistent/model.h5")


if __name__ == "__main__":
    unittest.main()

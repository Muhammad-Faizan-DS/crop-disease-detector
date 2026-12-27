"""Tests for app.py diagnose function — fully mocked, no model/prolog needed."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock heavy dependencies before importing app
sys.modules["tensorflow"] = MagicMock()
sys.modules["tensorflow.keras"] = MagicMock()
sys.modules["tensorflow.keras.models"] = MagicMock()
sys.modules["pyswip"] = MagicMock()
sys.modules["gradio"] = MagicMock()
sys.modules["gradio.themes"] = MagicMock()


class TestDiagnoseFunction(unittest.TestCase):
    def setUp(self):
        self.mock_classifier = MagicMock()
        self.mock_expert = MagicMock()

    @patch("app.expert_loaded", False)
    @patch("app.classifier_loaded", True)
    def test_no_prolog_returns_error(self):
        import app
        result = app.diagnose("image.jpg", "tomato", "vegetative", "normal")
        self.assertIn("PROLOG Engine Error", result)

    @patch("app.classifier_loaded", False)
    @patch("app.expert_loaded", True)
    def test_no_model_returns_error(self):
        import app
        result = app.diagnose("image.jpg", "tomato", "vegetative", "normal")
        self.assertIn("CNN Model Error", result)

    def test_no_image_returns_warning(self):
        import app
        result = app.diagnose(None, "tomato", "vegetative", "normal")
        self.assertIn("Please upload", result)

    @patch("app.expert_loaded", True)
    @patch("app.classifier_loaded", True)
    def test_successful_diagnosis(self):
        import app
        app.classifier = self.mock_classifier
        app.expert = self.mock_expert

        self.mock_classifier.predict.return_value = {
            "disease": "tomato_early_blight",
            "confidence": 0.92,
            "is_confident": True,
            "alternatives": [],
            "all_predictions": [],
        }
        self.mock_expert.get_diagnosis.return_value = {
            "disease": "tomato_early_blight",
            "description": "A common fungal disease",
            "urgency_level": 2,
            "urgency_label": "MODERATE",
            "treatments": [
                {"name": "copper_spray", "method": "Foliar spray", "frequency": "Weekly"}
            ],
            "preventions": [
                {"action": "Rotate crops", "reason": "Breaks disease cycle"}
            ],
        }

        result = app.diagnose("test.jpg", "tomato", "vegetative", "wet")

        self.assertIn("Tomato Early Blight", result)
        self.assertIn("92.0%", result)
        self.assertIn("Copper Spray", result)
        self.assertIn("Rotate crops", result)
        self.assertIn("MODERATE", result)

    @patch("app.expert_loaded", True)
    @patch("app.classifier_loaded", True)
    def test_low_confidence_shows_alternatives(self):
        import app
        app.classifier = self.mock_classifier
        app.expert = self.mock_expert

        self.mock_classifier.predict.return_value = {
            "disease": "tomato_late_blight",
            "confidence": 0.45,
            "is_confident": False,
            "alternatives": [
                {"disease": "potato_late_blight", "confidence": 0.30},
                {"disease": "tomato_early_blight", "confidence": 0.15},
            ],
            "all_predictions": [],
        }
        self.mock_expert.get_diagnosis.return_value = {
            "disease": "tomato_late_blight",
            "description": "Severe disease",
            "urgency_level": 3,
            "urgency_label": "HIGH",
            "treatments": [],
            "preventions": [],
        }

        result = app.diagnose("test.jpg", "tomato", "flowering", "wet")

        self.assertIn("Low Confidence", result)
        self.assertIn("Potato Late Blight", result)

    @patch("app.expert_loaded", True)
    @patch("app.classifier_loaded", True)
    def test_healthy_plant(self):
        import app
        app.classifier = self.mock_classifier
        app.expert = self.mock_expert

        self.mock_classifier.predict.return_value = {
            "disease": "healthy",
            "confidence": 0.95,
            "is_confident": True,
            "alternatives": [],
            "all_predictions": [],
        }
        self.mock_expert.get_diagnosis.return_value = {
            "disease": "healthy",
            "description": "No disease detected",
            "urgency_level": 0,
            "urgency_label": "NO ACTION NEEDED",
            "treatments": [],
            "preventions": [
                {"action": "Continue monitoring", "reason": "Prevention is key"}
            ],
        }

        result = app.diagnose("test.jpg", "potato", "seedling", "dry")

        self.assertIn("Healthy", result)
        self.assertIn("NO ACTION NEEDED", result)


if __name__ == "__main__":
    unittest.main()

"""Tests for prolog_engine.py — uses mocked pyswip."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock pyswip before importing
sys.modules["pyswip"] = MagicMock()


class TestHealthyDiagnosis(unittest.TestCase):
    @patch("prolog_engine.Prolog")
    def test_healthy_returns_no_treatment(self, mock_prolog_cls):
        from prolog_engine import CropDiseaseExpert
        expert = CropDiseaseExpert.__new__(CropDiseaseExpert)
        expert.prolog = mock_prolog_cls()
        result = expert.get_diagnosis("healthy", "vegetative", "normal")

        self.assertEqual(result["disease"], "healthy")
        self.assertEqual(result["urgency_level"], 0)
        self.assertEqual(len(result["treatments"]), 0)
        self.assertGreater(len(result["preventions"]), 0)


class TestDiseaseDiagnosis(unittest.TestCase):
    @patch("prolog_engine.Prolog")
    def setUp(self, mock_prolog_cls):
        from prolog_engine import CropDiseaseExpert
        self.expert = CropDiseaseExpert.__new__(CropDiseaseExpert)
        self.mock_prolog = MagicMock()
        self.expert.prolog = self.mock_prolog

    def test_returns_disease_info(self):
        self.mock_prolog.query.side_effect = [
            [{"Description": "A fungal disease", "CropType": "tomato"}],
            [{"UrgencyLevel": 2, "UrgencyLabel": "MODERATE"}],
            [{"TreatmentName": "copper_spray", "Method": "Foliar spray", "Frequency": "Weekly"}],
            [{"Action": "Remove infected leaves", "Reason": "Prevents spread"}],
        ]

        result = self.expert.get_diagnosis("tomato_early_blight", "vegetative", "wet")

        self.assertEqual(result["disease"], "tomato_early_blight")
        self.assertEqual(result["description"], "A fungal disease")
        self.assertEqual(result["urgency_level"], 2)
        self.assertEqual(len(result["treatments"]), 1)
        self.assertEqual(result["treatments"][0]["name"], "copper_spray")
        self.assertEqual(len(result["preventions"]), 1)

    def test_handles_empty_queries(self):
        self.mock_prolog.query.side_effect = [[], [], [], []]

        result = self.expert.get_diagnosis("unknown_disease", "seedling", "dry")

        self.assertEqual(result["disease"], "unknown_disease")
        self.assertEqual(result["description"], "")
        self.assertEqual(len(result["treatments"]), 0)
        self.assertEqual(len(result["preventions"]), 0)

    def test_handles_prolog_error(self):
        self.mock_prolog.query.side_effect = Exception("Prolog error")

        result = self.expert.get_diagnosis("tomato_late_blight", "flowering", "normal")

        self.assertEqual(result["disease"], "tomato_late_blight")
        self.assertEqual(result["description"], "")


class TestKnowledgeBaseLoading(unittest.TestCase):
    @patch("prolog_engine.Prolog")
    @patch("os.path.exists", return_value=False)
    def test_missing_kb_raises(self, mock_exists, mock_prolog_cls):
        from prolog_engine import CropDiseaseExpert
        with self.assertRaises(FileNotFoundError):
            CropDiseaseExpert()


if __name__ == "__main__":
    unittest.main()

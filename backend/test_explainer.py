import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.config import FEATURE_NAMES
from services.explainer import explain_prediction


class ExplainerTests(unittest.TestCase):
    def test_suspicious_score_gets_shap_reasons_even_for_binary_safe_class(self):
        input_data = pd.DataFrame(
            [[0] * len(FEATURE_NAMES)],
            columns=FEATURE_NAMES,
        )
        shap_values = np.zeros((1, len(FEATURE_NAMES), 2))
        shap_values[0, 0, 0] = 0.25
        fake_shap = SimpleNamespace(
            TreeExplainer=lambda model: SimpleNamespace(
                shap_values=lambda data, check_additivity: shap_values
            )
        )

        with patch(
            "services.explainer.importlib.import_module",
            return_value=fake_shap,
        ) as import_module:
            explanations = explain_prediction(
                model=SimpleNamespace(classes_=[0, 1]),
                input_data=input_data,
                phishing_probability=0.55,
            )

        import_module.assert_called_once_with("shap")
        self.assertIn("55.00% phishing score", explanations[0])
        self.assertTrue(
            any("Observed value: 0" in explanation for explanation in explanations)
        )

    def test_low_score_does_not_claim_url_is_safe(self):
        input_data = pd.DataFrame(
            [[0] * len(FEATURE_NAMES)],
            columns=FEATURE_NAMES,
        )

        with patch("services.explainer.importlib.import_module") as import_module:
            explanations = explain_prediction(
                model=SimpleNamespace(classes_=[0, 1]),
                input_data=input_data,
                phishing_probability=0.2,
            )

        import_module.assert_not_called()
        self.assertIn("20.00% phishing score", explanations[0])
        self.assertIn("not a guarantee", explanations[1])


if __name__ == "__main__":
    unittest.main()

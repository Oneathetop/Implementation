import unittest
from unittest.mock import patch

from services.predictor import predict_url


class PredictorTests(unittest.TestCase):
    def test_known_legitimate_apiit_url_is_not_classified_as_malicious(self):
        result = predict_url(
            "https://lms.apiit.lk/admin/tool/dataprivacy/summary.php"
        )

        self.assertEqual(result["prediction"], "Safe")
        self.assertLess(result["risk_score"], 0.5)

    def _predict_with_score(self, score, url="https://example.com"):
        with (
            patch(
                "services.predictor.random_forest_model.predict",
                return_value=[1],
            ),
            patch(
                "services.predictor.random_forest_model.predict_proba",
                return_value=[[score, 1 - score]],
            ),
            patch(
                "services.predictor.explain_prediction",
                return_value=[],
            ),
        ):
            return predict_url(url)

    def test_detected_file_extension_is_returned_separately_from_model_result(self):
        for url, extension in (
            ("https://example.com/download/setup.EXE?source=mail", ".exe"),
            ("https://example.com/download/app.apk", ".apk"),
        ):
            with self.subTest(extension=extension):
                result = self._predict_with_score(0.2, url)

                self.assertEqual(
                    result["detected_file_extensions"],
                    [extension],
                )
                self.assertEqual(result["prediction"], "Safe")
                self.assertEqual(
                    result["risk_category"],
                    "No Strong Indicators",
                )

    def test_file_extension_in_query_is_not_reported(self):
        result = self._predict_with_score(
            0.2,
            "https://example.com/download?file=setup.exe",
        )

        self.assertEqual(result["detected_file_extensions"], [])

    def test_score_below_review_threshold_is_not_called_safe(self):
        result = self._predict_with_score(0.3999)

        self.assertEqual(result["risk_category"], "No Strong Indicators")
        self.assertEqual(result["risk_level"], "Low Risk")
        self.assertEqual(result["risk_color"], "green")
        self.assertEqual(result["prediction"], "Safe")

    def test_review_threshold_is_inclusive(self):
        result = self._predict_with_score(0.40)

        self.assertEqual(result["risk_category"], "Suspicious")
        self.assertEqual(result["risk_level"], "Medium Risk")
        self.assertEqual(result["risk_color"], "amber")

    def test_high_risk_threshold_is_inclusive(self):
        result = self._predict_with_score(0.70)

        self.assertEqual(result["risk_category"], "Likely Phishing")
        self.assertEqual(result["risk_level"], "High Risk")
        self.assertEqual(result["risk_color"], "red")


if __name__ == "__main__":
    unittest.main()

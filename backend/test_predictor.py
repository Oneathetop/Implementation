import unittest

from services.predictor import predict_url


class PredictorTests(unittest.TestCase):
    def test_known_legitimate_apiit_url_is_not_classified_as_malicious(self):
        result = predict_url(
            "https://lms.apiit.lk/admin/tool/dataprivacy/summary.php"
        )

        self.assertEqual(result["prediction"], "Safe")
        self.assertLess(result["risk_score"], 0.5)


if __name__ == "__main__":
    unittest.main()

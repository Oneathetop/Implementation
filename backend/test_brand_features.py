import unittest

from ml.feature_extractor import extract_features


class BrandFeatureTests(unittest.TestCase):
    def test_official_brand_domain_is_distinguished(self):
        features = extract_features("https://accounts.google.com/signin")

        self.assertEqual(features["official_brand_domain"], 1)
        self.assertEqual(features["brand_in_hostname"], 1)
        self.assertEqual(features["brand_domain_mismatch"], 0)
        self.assertEqual(features["brand_lookalike"], 0)

    def test_brand_domain_mismatch_is_detected(self):
        features = extract_features(
            "https://google-login.example.net/login"
        )

        self.assertEqual(features["official_brand_domain"], 0)
        self.assertEqual(features["brand_in_hostname"], 1)
        self.assertEqual(features["brand_domain_mismatch"], 1)

    def test_brand_text_location_is_distinguished(self):
        features = extract_features(
            "https://example.com/google/login?account=google"
        )

        self.assertEqual(features["brand_in_hostname"], 0)
        self.assertEqual(features["brand_in_path"], 1)
        self.assertEqual(features["brand_in_query"], 1)

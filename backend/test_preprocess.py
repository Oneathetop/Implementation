import unittest

import pandas as pd

from ml.preprocess import merge_curated_rows, remove_duplicates


class PreprocessingTests(unittest.TestCase):
    def test_curated_label_overrides_raw_duplicate_without_reordering_raw(self):
        curated_url = (
            "https://lms.apiit.lk/admin/tool/dataprivacy/summary.php"
        )
        raw_duplicate_url = "https://example.org/resource"
        raw_df = pd.DataFrame(
            [
                {"URL": curated_url, "label": 0},
                {"URL": raw_duplicate_url, "label": 1},
                {"URL": raw_duplicate_url, "label": 0},
            ]
        )
        curated_df = pd.DataFrame(
            [{"URL": curated_url, "label": 1}]
        )

        result = remove_duplicates(
            merge_curated_rows(raw_df, curated_df)
        ).set_index("URL")

        self.assertEqual(result.loc[curated_url, "label"], 1)
        self.assertEqual(result.loc[raw_duplicate_url, "label"], 1)


if __name__ == "__main__":
    unittest.main()

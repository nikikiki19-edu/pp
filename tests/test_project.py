from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from micromobility.common import load_config, path_from_config
from micromobility.features import build_features
from micromobility.ingest import ingest_sources
from micromobility.models import regression_metrics


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs" / "config.json")

    def test_feature_table_has_no_target_leakage_in_feature_metadata(self):
        metadata = json.loads((ROOT / "data/processed/feature_metadata.json").read_text(encoding="utf-8"))
        self.assertNotIn("trips", metadata["numeric"])
        self.assertIn("trips_lag_7", metadata["numeric"])

    def test_ingest_is_idempotent(self):
        before = pd.read_csv(ROOT / "data/raw/trips.csv")
        ingest_sources(self.config)
        after = pd.read_csv(ROOT / "data/raw/trips.csv")
        self.assertEqual(len(before), len(after))
        self.assertEqual(len(after), len(after.drop_duplicates(["date", "district"])))

    def test_metrics_are_finite(self):
        metrics = regression_metrics([1, 2, 3], [1, 2, 4])
        self.assertTrue(all(pd.notna(value) for value in metrics.values()))

    def test_feature_pipeline_is_repeatable(self):
        first = build_features(self.config)
        second = build_features(self.config)
        pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()

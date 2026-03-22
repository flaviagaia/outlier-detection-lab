from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import build_analysis_dataset
from src.outlier_analysis import _iqr_mask, _modified_zscore_mask


class NycTlcOutlierPipelineTest(unittest.TestCase):
    def test_statistical_masks_flag_extreme_values(self):
        series = pd.Series([10, 11, 10.5, 9.8, 10.2, 150])
        self.assertEqual(int(_iqr_mask(series).sum()), 1)
        self.assertEqual(int(_modified_zscore_mask(series).sum()), 1)

    def test_build_analysis_dataset_generates_expected_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "raw.parquet"
            output_path = Path(tmpdir) / "processed.parquet"
            frame = pd.DataFrame(
                {
                    "VendorID": [1, 2, 1],
                    "tpep_pickup_datetime": pd.to_datetime(["2024-01-01 10:00:00", "2024-01-01 11:00:00", "2024-01-01 12:00:00"]),
                    "tpep_dropoff_datetime": pd.to_datetime(["2024-01-01 10:20:00", "2024-01-01 11:25:00", "2024-01-01 12:45:00"]),
                    "passenger_count": [1, 2, 1],
                    "trip_distance": [2.0, 5.5, 10.0],
                    "RatecodeID": [1.0, 1.0, 1.0],
                    "PULocationID": [100, 101, 102],
                    "DOLocationID": [200, 201, 202],
                    "payment_type": [1, 2, 1],
                    "fare_amount": [12.0, 25.0, 40.0],
                    "tip_amount": [2.0, 0.0, 8.0],
                    "tolls_amount": [0.0, 0.0, 5.0],
                    "total_amount": [18.5, 29.0, 56.5],
                    "congestion_surcharge": [2.5, 2.5, 2.5],
                    "Airport_fee": [0.0, 0.0, 0.0],
                }
            )
            frame.to_parquet(raw_path, index=False)

            processed = build_analysis_dataset(raw_path=raw_path, output_path=output_path, sample_size=10)
            self.assertTrue(output_path.exists())
            self.assertIn("trip_duration_minutes", processed.columns)
            self.assertIn("speed_mph", processed.columns)
            self.assertIn("tip_pct", processed.columns)


if __name__ == "__main__":
    unittest.main()

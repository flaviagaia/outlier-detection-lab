from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "yellow_tripdata_2024-01.parquet"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "nyc_tlc_outlier_sample.parquet"
SOURCE_PAGE = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
SOURCE_FILE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"

COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "tolls_amount",
    "total_amount",
    "congestion_surcharge",
    "Airport_fee",
]


def build_analysis_dataset(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
    sample_size: int = 200_000,
    random_state: int = 42,
) -> pd.DataFrame:
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw TLC parquet not found at {raw_path}. Download it from the official NYC TLC source first."
        )

    frame = pd.read_parquet(raw_path, columns=COLUMNS).copy()
    frame["trip_duration_minutes"] = (
        (frame["tpep_dropoff_datetime"] - frame["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    )
    frame = frame[
        (frame["trip_duration_minutes"] > 0)
        & (frame["trip_duration_minutes"] <= 240)
        & (frame["trip_distance"] >= 0)
        & (frame["trip_distance"] <= 200)
        & (frame["total_amount"] >= 0)
        & (frame["fare_amount"] >= 0)
    ].copy()

    frame["speed_mph"] = frame["trip_distance"] / (frame["trip_duration_minutes"] / 60.0)
    frame["tip_pct"] = 0.0
    valid_fare = frame["fare_amount"] > 0
    frame.loc[valid_fare, "tip_pct"] = (frame.loc[valid_fare, "tip_amount"] / frame.loc[valid_fare, "fare_amount"]) * 100
    frame["pickup_hour"] = frame["tpep_pickup_datetime"].dt.hour
    frame["pickup_dayofweek"] = frame["tpep_pickup_datetime"].dt.dayofweek

    frame = frame[
        (frame["speed_mph"] >= 0)
        & (frame["speed_mph"] <= 100)
        & (frame["tip_pct"] >= 0)
        & (frame["tip_pct"] <= 200)
    ].copy()

    if len(frame) > sample_size:
        frame = frame.sample(n=sample_size, random_state=random_state).sort_values("tpep_pickup_datetime").reset_index(drop=True)
    else:
        frame = frame.sort_values("tpep_pickup_datetime").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    return frame


def load_analysis_dataset(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run the dataset preparation step first."
        )
    return pd.read_parquet(path)

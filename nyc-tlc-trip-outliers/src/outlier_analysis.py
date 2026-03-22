from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from .data_pipeline import PROCESSED_DATA_PATH, load_analysis_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SUMMARY_PATH = ARTIFACTS_DIR / "outlier_summary.json"
COUNTS_PLOT_PATH = ARTIFACTS_DIR / "outlier_counts.png"
SCATTER_PLOT_PATH = ARTIFACTS_DIR / "isolation_forest_scatter.png"
BOXPLOT_PATH = ARTIFACTS_DIR / "boxplots_key_variables.png"
OUTLIER_SAMPLE_PATH = ARTIFACTS_DIR / "top_outlier_examples.csv"

NUMERIC_COLUMNS = [
    "passenger_count",
    "trip_distance",
    "trip_duration_minutes",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "speed_mph",
    "tip_pct",
    "pickup_hour",
    "pickup_dayofweek",
]


def _iqr_mask(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def _modified_zscore_mask(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    median = series.median()
    mad = np.median(np.abs(series - median))
    if mad == 0:
        return pd.Series(False, index=series.index)
    modified_z = 0.6745 * (series - median) / mad
    return np.abs(modified_z) > threshold


def run_outlier_analysis(random_state: int = 42) -> dict:
    frame = load_analysis_dataset(PROCESSED_DATA_PATH).copy()

    feature_subset = frame[NUMERIC_COLUMNS].fillna(0)
    scaled = RobustScaler().fit_transform(feature_subset)

    iqr_any = pd.Series(False, index=frame.index)
    mz_any = pd.Series(False, index=frame.index)
    for column in ["trip_distance", "trip_duration_minutes", "total_amount", "speed_mph", "tip_pct"]:
        iqr_any = iqr_any | _iqr_mask(frame[column])
        mz_any = mz_any | _modified_zscore_mask(frame[column])

    isolation_forest = IsolationForest(
        n_estimators=250,
        contamination=0.02,
        random_state=random_state,
        n_jobs=-1,
    )
    isolation_labels = isolation_forest.fit_predict(scaled)
    iforest_mask = isolation_labels == -1

    lof_sample_size = min(25_000, len(frame))
    lof_frame = feature_subset.sample(n=lof_sample_size, random_state=random_state)
    lof_scaled = RobustScaler().fit_transform(lof_frame)
    lof = LocalOutlierFactor(n_neighbors=35, contamination=0.02)
    lof_labels = lof.fit_predict(lof_scaled)
    lof_mask = pd.Series(False, index=frame.index)
    lof_mask.loc[lof_frame.index] = lof_labels == -1

    frame["iqr_outlier"] = iqr_any
    frame["modified_zscore_outlier"] = mz_any
    frame["isolation_forest_outlier"] = iforest_mask
    frame["lof_outlier"] = lof_mask
    frame["outlier_votes"] = frame[
        ["iqr_outlier", "modified_zscore_outlier", "isolation_forest_outlier", "lof_outlier"]
    ].sum(axis=1)

    top_outliers = frame.sort_values(
        ["outlier_votes", "total_amount", "speed_mph"],
        ascending=[False, False, False],
    ).head(150)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    top_outliers.to_csv(OUTLIER_SAMPLE_PATH, index=False)

    summary = {
        "n_rows": int(len(frame)),
        "iqr_outliers": int(frame["iqr_outlier"].sum()),
        "modified_zscore_outliers": int(frame["modified_zscore_outlier"].sum()),
        "isolation_forest_outliers": int(frame["isolation_forest_outlier"].sum()),
        "lof_outliers": int(frame["lof_outlier"].sum()),
        "consensus_outliers_3plus": int((frame["outlier_votes"] >= 3).sum()),
        "numeric_columns": NUMERIC_COLUMNS,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    counts = pd.Series(
        {
            "IQR": summary["iqr_outliers"],
            "Modified Z-score": summary["modified_zscore_outliers"],
            "Isolation Forest": summary["isolation_forest_outliers"],
            "LOF": summary["lof_outliers"],
            "Consensus (3+)": summary["consensus_outliers_3plus"],
        }
    )
    plt.figure(figsize=(9, 5))
    plt.bar(counts.index, counts.values, color=["#2563eb", "#0f766e", "#b45309", "#7c3aed", "#dc2626"])
    plt.title("Outlier counts by method")
    plt.ylabel("Flagged records")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(COUNTS_PLOT_PATH, dpi=170)
    plt.close()

    scatter_sample = frame.sample(n=min(15_000, len(frame)), random_state=random_state)
    plt.figure(figsize=(8, 6))
    plt.scatter(
        scatter_sample["trip_distance"],
        scatter_sample["total_amount"],
        c=scatter_sample["isolation_forest_outlier"].map({False: "#94a3b8", True: "#dc2626"}),
        s=8,
        alpha=0.5,
    )
    plt.xlabel("Trip distance")
    plt.ylabel("Total amount")
    plt.title("Isolation Forest outliers on NYC TLC trips")
    plt.tight_layout()
    plt.savefig(SCATTER_PLOT_PATH, dpi=170)
    plt.close()

    boxplot_columns = [
        "trip_distance",
        "trip_duration_minutes",
        "total_amount",
        "speed_mph",
        "tip_pct",
    ]
    boxplot_sample = frame[boxplot_columns].sample(n=min(25_000, len(frame)), random_state=random_state)
    fig, axes = plt.subplots(1, len(boxplot_columns), figsize=(18, 5))
    for axis, column in zip(axes, boxplot_columns):
        axis.boxplot(boxplot_sample[column], vert=True, patch_artist=True, boxprops={"facecolor": "#93c5fd"})
        axis.set_title(column)
        axis.grid(alpha=0.15)
    fig.suptitle("Boxplots of key variables for outlier analysis")
    fig.tight_layout()
    fig.savefig(BOXPLOT_PATH, dpi=170)
    plt.close(fig)

    return summary

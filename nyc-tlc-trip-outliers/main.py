from __future__ import annotations

from src.data_pipeline import PROCESSED_DATA_PATH, RAW_DATA_PATH, SOURCE_FILE_URL, build_analysis_dataset
from src.outlier_analysis import (
    BOXPLOT_PATH,
    COUNTS_PLOT_PATH,
    OUTLIER_SAMPLE_PATH,
    SCATTER_PLOT_PATH,
    SUMMARY_PATH,
    run_outlier_analysis,
)


def main() -> None:
    if not PROCESSED_DATA_PATH.exists():
        build_analysis_dataset()

    summary = run_outlier_analysis()

    print("NYC TLC Trip Outlier Detection Lab")
    print("-" * 40)
    print(f"Raw source: {RAW_DATA_PATH}")
    print(f"Official URL: {SOURCE_FILE_URL}")
    print(f"Rows analyzed: {summary['n_rows']}")
    print(f"IQR outliers: {summary['iqr_outliers']}")
    print(f"Modified Z-score outliers: {summary['modified_zscore_outliers']}")
    print(f"Isolation Forest outliers: {summary['isolation_forest_outliers']}")
    print(f"LOF outliers: {summary['lof_outliers']}")
    print(f"Consensus outliers (3+ methods): {summary['consensus_outliers_3plus']}")
    print(f"Summary saved to: {SUMMARY_PATH}")
    print(f"Counts plot saved to: {COUNTS_PLOT_PATH}")
    print(f"Scatter plot saved to: {SCATTER_PLOT_PATH}")
    print(f"Boxplot saved to: {BOXPLOT_PATH}")
    print(f"Outlier sample saved to: {OUTLIER_SAMPLE_PATH}")


if __name__ == "__main__":
    main()

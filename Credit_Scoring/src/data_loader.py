"""Data loading and cleaning utilities for the credit scoring project."""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import fetch_openml

from src.config import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    ensure_project_directories,
)


def clean_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with simple snake_case column names."""
    cleaned = dataframe.copy()
    cleaned.columns = (
        cleaned.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return cleaned


def clean_credit_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean raw credit data before feature engineering."""
    cleaned = clean_column_names(dataframe)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    text_columns = cleaned.select_dtypes(include=["object", "category"]).columns
    for column in text_columns:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .replace({"?": pd.NA, "": pd.NA})
        )

    return cleaned


def load_credit_data(force_download: bool = False) -> pd.DataFrame:
    """Load the German Credit dataset from cache or OpenML.

    The target column is named ``class`` and contains ``good`` or ``bad``.
    """
    ensure_project_directories()

    if RAW_DATA_PATH.exists() and not force_download:
        dataframe = pd.read_csv(RAW_DATA_PATH)
        return clean_credit_data(dataframe)

    openml_data = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
        parser="auto",
    )
    dataframe = clean_credit_data(openml_data.frame)

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")

    dataframe.to_csv(RAW_DATA_PATH, index=False)
    return dataframe


def save_processed_data(dataframe: pd.DataFrame) -> None:
    """Save the cleaned and feature-engineered dataset."""
    ensure_project_directories()
    dataframe.to_csv(PROCESSED_DATA_PATH, index=False)


def summarize_dataset(dataframe: pd.DataFrame) -> dict[str, int]:
    """Create simple dataset summary counts for reports or notebooks."""
    return {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
    }


"""Feature preprocessing helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import NEGATIVE_CLASS, POSITIVE_CLASS, TARGET_COLUMN


def split_features_target(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split input data into features and binary target values.

    ``good`` credit is encoded as 1 and ``bad`` credit is encoded as 0.
    """
    features = dataframe.drop(columns=[TARGET_COLUMN])
    target = dataframe[TARGET_COLUMN].map(
        {
            NEGATIVE_CLASS: 0,
            POSITIVE_CLASS: 1,
        }
    )

    if target.isna().any():
        unknown_values = dataframe.loc[target.isna(), TARGET_COLUMN].unique()
        raise ValueError(f"Unknown target labels found: {unknown_values}")

    return features, target.astype(int)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing for numeric and categorical columns."""
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [
        column for column in features.columns if column not in numeric_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

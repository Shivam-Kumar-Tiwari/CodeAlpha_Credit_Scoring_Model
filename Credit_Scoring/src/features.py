"""Feature engineering for credit scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_credit_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create beginner-friendly financial risk features.

    These features use applicant information only, not the target label.
    """
    engineered = dataframe.copy()

    if {"credit_amount", "duration"}.issubset(engineered.columns):
        safe_duration = engineered["duration"].replace(0, np.nan)
        engineered["credit_amount_per_month"] = (
            engineered["credit_amount"] / safe_duration
        ).fillna(engineered["credit_amount"])
        engineered["long_term_loan"] = (engineered["duration"] >= 24).astype(int)
        engineered["high_credit_amount"] = (
            engineered["credit_amount"] >= 5000
        ).astype(int)

    if "age" in engineered.columns:
        engineered["young_applicant"] = (engineered["age"] < 25).astype(int)
        engineered["senior_applicant"] = (engineered["age"] >= 60).astype(int)

    if {"credit_amount", "installment_commitment"}.issubset(engineered.columns):
        engineered["installment_amount_proxy"] = (
            engineered["credit_amount"] * engineered["installment_commitment"] / 100
        )

    return engineered


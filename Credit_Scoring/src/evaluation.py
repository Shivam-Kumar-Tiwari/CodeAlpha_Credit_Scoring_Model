"""Model evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_classifier(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calculate evaluation metrics and a classification report."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions)),
        "recall": float(recall_score(target, predictions)),
        "f1_score": float(f1_score(target, predictions)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }

    report = classification_report(
        target,
        predictions,
        target_names=["bad", "good"],
        output_dict=True,
        zero_division=0,
    )
    report_frame = pd.DataFrame(report).transpose()
    return metrics, report_frame


def save_model(model: Pipeline, path: Path) -> None:
    """Save a trained model pipeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def save_metrics(metrics: dict, path: Path) -> None:
    """Save metrics as readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, default=str)


def get_feature_importance(model: Pipeline, top_n: int = 20) -> pd.DataFrame:
    """Extract feature importance from tree models or linear coefficients."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("numeric__", "").replace("categorical__", "")
        for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        importance_values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importance_values = abs(classifier.coef_[0])
    else:
        raise TypeError("The classifier does not expose feature importance values.")

    importance_frame = pd.DataFrame(
        {
            "feature": clean_names,
            "importance": importance_values,
        }
    )
    return (
        importance_frame.sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


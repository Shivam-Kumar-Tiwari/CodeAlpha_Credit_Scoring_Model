"""Plotting utilities for model analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, RANDOM_STATE


def set_plot_style() -> None:
    """Apply a clean visual style to all project plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 160


def save_current_plot(path: Path) -> None:
    """Save and close the active Matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_target_distribution(
    dataframe: pd.DataFrame,
    target_column: str,
    path: Path,
) -> None:
    """Plot the class distribution."""
    set_plot_style()
    plt.figure(figsize=(7, 5))
    order = dataframe[target_column].value_counts().index
    axis = sns.countplot(
        data=dataframe,
        x=target_column,
        order=order,
        hue=target_column,
    )
    axis.set_title("Credit Class Distribution")
    axis.set_xlabel("Credit Class")
    axis.set_ylabel("Number of Customers")
    if axis.legend_ is not None:
        axis.legend_.remove()
    save_current_plot(path)


def plot_missing_values(dataframe: pd.DataFrame, path: Path) -> None:
    """Plot missing values by column."""
    set_plot_style()
    missing_counts = dataframe.isna().sum().sort_values(ascending=False)
    missing_counts = missing_counts[missing_counts > 0].head(15)

    if missing_counts.empty:
        missing_counts = pd.Series({"No missing values": 0})

    plt.figure(figsize=(9, 5))
    axis = sns.barplot(
        x=missing_counts.values,
        y=missing_counts.index,
        color="#4c78a8",
    )
    axis.set_title("Missing Values by Column")
    axis.set_xlabel("Missing Values")
    axis.set_ylabel("Column")
    save_current_plot(path)


def plot_numeric_distributions(dataframe: pd.DataFrame, path: Path) -> None:
    """Plot histograms for the main numeric fields."""
    set_plot_style()
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns[:8]

    if len(numeric_columns) == 0:
        return

    axes = dataframe[numeric_columns].hist(
        bins=20,
        figsize=(12, 8),
        color="#59a14f",
        edgecolor="white",
    )
    for axis in axes.flatten():
        axis.set_ylabel("Count")
    plt.suptitle("Numeric Feature Distributions", y=1.02)
    save_current_plot(path)


def plot_correlation_heatmap(
    dataframe: pd.DataFrame,
    target_column: str,
    path: Path,
) -> None:
    """Plot a numeric correlation heatmap, including encoded target."""
    set_plot_style()
    correlation_data = dataframe.copy()

    if target_column in correlation_data.columns:
        correlation_data["target_good_credit"] = (
            correlation_data[target_column].map({"bad": 0, "good": 1}).astype(int)
        )
        correlation_data = correlation_data.drop(columns=[target_column])

    numeric_data = correlation_data.select_dtypes(include=["number"])
    correlation_matrix = numeric_data.corr(numeric_only=True)

    plt.figure(figsize=(12, 9))
    axis = sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.5,
    )
    axis.set_title("Correlation Heatmap")
    save_current_plot(path)


def plot_model_comparison(results: pd.DataFrame, path: Path) -> None:
    """Plot cross-validation ROC-AUC scores for all baseline models."""
    set_plot_style()
    plt.figure(figsize=(9, 5))
    axis = sns.barplot(
        data=results,
        x="roc_auc_mean",
        y="model",
        hue="model",
        legend=False,
        palette="viridis",
    )
    axis.set_title("Cross-Validation Model Comparison")
    axis.set_xlabel("Mean ROC-AUC")
    axis.set_ylabel("Model")
    axis.set_xlim(0.0, 1.0)
    save_current_plot(path)


def plot_confusion_matrix(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    path: Path,
) -> None:
    """Plot a confusion matrix for test predictions."""
    set_plot_style()
    predictions = model.predict(features)
    display = ConfusionMatrixDisplay.from_predictions(
        target,
        predictions,
        display_labels=["bad", "good"],
        cmap="Blues",
        values_format="d",
    )
    display.ax_.set_title("Confusion Matrix")
    save_current_plot(path)


def plot_roc_curve(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    path: Path,
) -> None:
    """Plot the ROC curve for the positive class."""
    set_plot_style()
    probabilities = model.predict_proba(features)[:, 1]
    display = RocCurveDisplay.from_predictions(target, probabilities)
    display.ax_.set_title("ROC Curve")
    display.ax_.plot([0, 1], [0, 1], linestyle="--", color="gray")
    save_current_plot(path)


def plot_feature_importance(importance: pd.DataFrame, path: Path) -> None:
    """Plot top feature importances."""
    set_plot_style()
    plt.figure(figsize=(10, 7))
    axis = sns.barplot(
        data=importance.sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        hue="feature",
        legend=False,
        palette="crest",
    )
    axis.set_title("Top Feature Importances")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Feature")
    save_current_plot(path)


def plot_learning_curve(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    path: Path,
) -> None:
    """Plot training and validation ROC-AUC across training sizes."""
    set_plot_style()
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        features,
        target,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        train_sizes=np.linspace(0.2, 1.0, 5),
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    validation_mean = validation_scores.mean(axis=1)
    validation_std = validation_scores.std(axis=1)

    plt.figure(figsize=(9, 5))
    plt.plot(train_sizes, train_mean, marker="o", label="Training ROC-AUC")
    plt.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
    )
    plt.plot(
        train_sizes,
        validation_mean,
        marker="o",
        label="Validation ROC-AUC",
    )
    plt.fill_between(
        train_sizes,
        validation_mean - validation_std,
        validation_mean + validation_std,
        alpha=0.15,
    )
    plt.title("Learning Curve")
    plt.xlabel("Training Examples")
    plt.ylabel("ROC-AUC")
    plt.ylim(0.0, 1.05)
    plt.legend()
    save_current_plot(path)

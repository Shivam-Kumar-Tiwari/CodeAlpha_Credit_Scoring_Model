"""Model training, cross-validation, and hyperparameter tuning utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, RANDOM_STATE

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


def build_candidate_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """Create baseline models for cross-validation comparison."""
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        class_weight="balanced",
                        n_estimators=150,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    GradientBoostingClassifier(random_state=RANDOM_STATE),
                ),
            ]
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    XGBClassifier(
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        learning_rate=0.05,
                        max_depth=3,
                        n_estimators=150,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                        subsample=0.9,
                    ),
                ),
            ]
        )

    return models


def compare_models(
    models: dict[str, Pipeline],
    features: pd.DataFrame,
    target: pd.Series,
) -> pd.DataFrame:
    """Evaluate candidate models with stratified cross-validation."""
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    for model_name, model in models.items():
        scores = cross_validate(
            model,
            features,
            target,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        row = {"model": model_name}
        for metric_name in scoring:
            values = scores[f"test_{metric_name}"]
            row[f"{metric_name}_mean"] = values.mean()
            row[f"{metric_name}_std"] = values.std()
        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def build_tuning_spaces(
    preprocessor: ColumnTransformer,
) -> dict[str, tuple[Pipeline, dict[str, list]]]:
    """Create model pipelines and hyperparameter grids."""
    tuning_spaces: dict[str, tuple[Pipeline, dict[str, list]]] = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_depth": [3, 5, 8, None],
                "classifier__min_samples_leaf": [1, 5, 10],
            },
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__max_features": ["sqrt", "log2"],
            },
        ),
    }

    if XGBClassifier is not None:
        tuning_spaces["XGBoost"] = (
            Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    (
                        "classifier",
                        XGBClassifier(
                            eval_metric="logloss",
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
        )

    return tuning_spaces


def tune_models(
    preprocessor: ColumnTransformer,
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[str, GridSearchCV, pd.DataFrame]:
    """Tune multiple models and return the best one by ROC-AUC."""
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    rows = []
    best_name = ""
    best_search = None
    best_score = float("-inf")

    for model_name, (model, parameter_grid) in build_tuning_spaces(
        preprocessor
    ).items():
        search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        search.fit(features, target)

        rows.append(
            {
                "model": model_name,
                "best_roc_auc": search.best_score_,
                "best_params": search.best_params_,
            }
        )

        if search.best_score_ > best_score:
            best_name = model_name
            best_search = search
            best_score = search.best_score_

    if best_search is None:
        raise RuntimeError("Model tuning did not produce a fitted estimator.")

    results = pd.DataFrame(rows).sort_values(
        "best_roc_auc",
        ascending=False,
    )
    return best_name, best_search, results.reset_index(drop=True)


def tune_random_forest(
    preprocessor: ColumnTransformer,
    features: pd.DataFrame,
    target: pd.Series,
) -> GridSearchCV:
    """Optimize only a Random Forest model with grid search."""
    model, parameter_grid = build_tuning_spaces(preprocessor)["Random Forest"]
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    search.fit(features, target)
    return search


"""Train and evaluate the credit scoring model."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    CV_RESULTS_PATH,
    FEATURE_IMPORTANCE_PATH,
    IMAGES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TUNING_RESULTS_PATH,
    ensure_project_directories,
)
from src.data_loader import (
    load_credit_data,
    save_processed_data,
    summarize_dataset,
)
from src.evaluation import (
    evaluate_classifier,
    get_feature_importance,
    save_metrics,
    save_model,
)
from src.features import engineer_credit_features
from src.modeling import build_candidate_models, compare_models, tune_models
from src.preprocessing import build_preprocessor, split_features_target
from src.visualization import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_learning_curve,
    plot_missing_values,
    plot_model_comparison,
    plot_numeric_distributions,
    plot_roc_curve,
    plot_target_distribution,
)


def run_training() -> dict[str, Any]:
    """Run the full training workflow and save all project artifacts."""
    ensure_project_directories()

    raw_dataframe = load_credit_data()
    dataframe = engineer_credit_features(raw_dataframe)
    save_processed_data(dataframe)

    dataset_summary = summarize_dataset(dataframe)
    features, target = split_features_target(dataframe)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(x_train)
    candidate_models = build_candidate_models(preprocessor)
    cv_results = compare_models(candidate_models, x_train, y_train)
    cv_results.to_csv(CV_RESULTS_PATH, index=False)

    best_model_name, search, tuning_results = tune_models(
        preprocessor,
        x_train,
        y_train,
    )
    tuning_results.to_csv(TUNING_RESULTS_PATH, index=False)

    best_model = search.best_estimator_
    metrics, report_frame = evaluate_classifier(best_model, x_test, y_test)
    report_frame.to_csv(CLASSIFICATION_REPORT_PATH)

    feature_importance = get_feature_importance(best_model, top_n=20)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    all_metrics = {
        "dataset_summary": dataset_summary,
        "best_model": best_model_name,
        "best_params": search.best_params_,
        "best_cross_validation_roc_auc": float(search.best_score_),
        "test_metrics": metrics,
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
    }

    save_model(best_model, MODEL_PATH)
    save_metrics(all_metrics, METRICS_PATH)

    plot_target_distribution(
        dataframe,
        TARGET_COLUMN,
        IMAGES_DIR / "class_distribution.png",
    )
    plot_missing_values(dataframe, IMAGES_DIR / "missing_values.png")
    plot_numeric_distributions(
        dataframe,
        IMAGES_DIR / "numeric_distributions.png",
    )
    plot_correlation_heatmap(
        dataframe,
        TARGET_COLUMN,
        IMAGES_DIR / "correlation_heatmap.png",
    )
    plot_model_comparison(cv_results, IMAGES_DIR / "model_comparison.png")
    plot_confusion_matrix(
        best_model,
        x_test,
        y_test,
        IMAGES_DIR / "confusion_matrix.png",
    )
    plot_roc_curve(best_model, x_test, y_test, IMAGES_DIR / "roc_curve.png")
    plot_feature_importance(
        feature_importance,
        IMAGES_DIR / "feature_importance.png",
    )
    plot_learning_curve(
        best_model,
        x_train,
        y_train,
        IMAGES_DIR / "learning_curve.png",
    )

    return {
        "metrics": all_metrics,
        "cv_results": cv_results,
        "tuning_results": tuning_results,
        "model_path": MODEL_PATH,
        "metrics_path": METRICS_PATH,
    }


if __name__ == "__main__":
    result = run_training()
    metrics = result["metrics"]["test_metrics"]
    metrics_frame = pd.DataFrame([metrics]).T.rename(columns={0: "score"})
    print("Training complete. Test metrics:")
    print(metrics_frame.round(4))
    print(f"\nBest model: {result['metrics']['best_model']}")
    print(f"Saved model to: {result['model_path']}")
    print(f"Saved metrics to: {result['metrics_path']}")


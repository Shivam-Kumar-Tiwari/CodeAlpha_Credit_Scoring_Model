"""Project configuration values."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
IMAGES_DIR = ROOT_DIR / "images"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_DATA_PATH = RAW_DATA_DIR / "german_credit.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "german_credit_engineered.csv"
MODEL_PATH = MODELS_DIR / "best_credit_scoring_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CV_RESULTS_PATH = REPORTS_DIR / "cross_validation_results.csv"
TUNING_RESULTS_PATH = REPORTS_DIR / "hyperparameter_tuning_results.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"

TARGET_COLUMN = "class"
POSITIVE_CLASS = "good"
NEGATIVE_CLASS = "bad"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def ensure_project_directories() -> None:
    """Create folders used by the training workflow."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        IMAGES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


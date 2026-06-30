"""Main entry point for the Credit Scoring project."""

from src.train import run_training


def main() -> None:
    """Train the model and print the most important results."""
    result = run_training()
    metrics = result["metrics"]["test_metrics"]

    print("\nCredit Scoring training complete.")
    print(f"Best model: {result['metrics']['best_model']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"AUC: {metrics['roc_auc']:.4f}")
    print(f"Model saved to: {result['model_path']}")


if __name__ == "__main__":
    main()


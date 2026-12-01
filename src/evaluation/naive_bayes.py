from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB

from src.models.naive_bayes import GaussianNaiveBayes
from src.preprocessing import prepare_data


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "naive_bayes"


def evaluate_naive_bayes(output_dir=OUTPUT_DIR):
    """Compare both models on the shared holdout and write report artefacts."""
    data = prepare_data(
        task="classification",
        preprocessing_config={"impute": True, "scaling": "standard"},
        validation_size=0.2,
        random_state=42,
    )
    X_train, y_train, X_val, y_val = (
        data[key].to_numpy() for key in ("X_train", "y_train", "X_val", "y_val")
    )
    models = {
        "Gaussian Naive Bayes (scratch)": GaussianNaiveBayes(),
        "GaussianNB (scikit-learn)": GaussianNB(),
    }
    predictions = {}
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = predictions[name] = model.predict(X_val)
        phishing_column = np.flatnonzero(model.classes_ == 1).item()
        risk = model.predict_proba(X_val)[:, phishing_column]
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_val, predicted),
            "precision": precision_score(y_val, predicted, zero_division=0),
            "recall": recall_score(y_val, predicted, zero_division=0),
            "f1": f1_score(y_val, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y_val, risk),
        })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "validation_metrics.csv", index=False)

    plots = list(predictions.items())
    if np.array_equal(plots[0][1], plots[1][1]):
        plots = [("Gaussian Naive Bayes — kedua model", plots[0][1])]
    figure, axes = plt.subplots(1, len(plots), figsize=(6 * len(plots), 4.5), squeeze=False)
    try:
        for ax, (title, predicted) in zip(axes[0], plots):
            ConfusionMatrixDisplay.from_predictions(
                y_val, predicted, labels=[0, 1], display_labels=["Aman", "Phishing"],
                ax=ax, colorbar=False, cmap="Blues",
            )
            ax.set(title=title, xlabel="Prediksi", ylabel="Label aktual")
        figure.tight_layout()
        figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    finally:
        plt.close(figure)
    return metrics


if __name__ == "__main__":
    print(evaluate_naive_bayes().to_string(index=False))

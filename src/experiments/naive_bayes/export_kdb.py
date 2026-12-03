from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import (
    CONFIRMATION_FOLD_SEED, DATA_DIR, FINAL_KDB_K, FINAL_KDB_PENALTY, FINAL_KDB_SUBMISSION_PATH,
    SELECTED_KDB_BINS, SELECTED_KDB_CLEANING,
)
from .utils.kdb import fit_log_likelihood_weights
from .utils.pipeline import _kdb_components, _oof_weight_inputs


def predict_weighted_kdb(X_train, y_train, X_eval):
    settings = {"k": FINAL_KDB_K, "cleaning": SELECTED_KDB_CLEANING, "n_bins": SELECTED_KDB_BINS}
    with threadpool_limits(limits=1):
        oof, oof_priors = _oof_weight_inputs(X_train, y_train, 3, CONFIRMATION_FOLD_SEED, **settings)
        weights, bias = fit_log_likelihood_weights(oof, oof_priors, y_train, penalty=FINAL_KDB_PENALTY)
        components, prior = _kdb_components(X_train, y_train, X_eval, **settings)
        logits = prior + components @ weights + bias
        if not np.isfinite(logits).all():
            raise ValueError("Weighted KDB requires finite scores")
        return np.exp(-np.logaddexp(0, -logits))


def export_weighted_kdb(train, *, data_dir=DATA_DIR, output_path=FINAL_KDB_SUBMISSION_PATH):
    data_dir, output_path = Path(data_dir), Path(output_path)
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": "string"})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": "string"})
    ids = test["id"]
    if (
        list(sample.columns) != ["id", "target"] or ids.isna().any()
        or not ids.is_unique or not ids.equals(sample["id"])
    ):
        raise ValueError("Kaggle test IDs must match the sample submission in order and be unique")

    X, y = train.drop(columns=["id", "target"]), train["target"]
    probability = predict_weighted_kdb(X, y, test.drop(columns="id"))

    submission = pd.DataFrame({"id": ids, "target": probability})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission


if __name__ == "__main__":
    labeled = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": "string"})
    submission = export_weighted_kdb(labeled)
    print(f"{len(submission):,} predictions written to {FINAL_KDB_SUBMISSION_PATH}")

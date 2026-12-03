import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import BASELINE_ALPHA, BASELINE_BINS, DATA_DIR, FINAL_NAIVE_BAYES_DIR, FROZEN_HYPERLINK_PAIR
from .utils.pipeline import _phishing_probability, fit_categorical
from .utils.preprocessing import NaiveBayesBinner


def export_candidate(train, config, *, data_dir, output_dir):
    if config["family"] != "categorical":
        raise ValueError("Submission requires a Categorical NB candidate")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": "string"})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": "string"})
    ids = test["id"]
    if (
        list(sample.columns) != ["id", "target"] or ids.isna().any()
        or not ids.is_unique or not ids.equals(sample["id"])
    ):
        raise ValueError("Kaggle test IDs must match the sample submission in order and be unique")

    X_train = train.drop(columns=["id", "target"])
    y_train = train["target"]
    prep = NaiveBayesBinner(config["n_bins"], hyperlink_pair=config.get("hyperlink_pair"))
    with threadpool_limits(limits=1):
        X_train = prep.fit_transform(X_train)
        X_test = test.drop(columns=["id"])
        model = fit_categorical(prep, X_train, y_train, config["alpha"], config.get("alpha_pair"))
        probability = _phishing_probability(model, prep.transform(X_test))
        if not (np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all()):
            raise ValueError("Submission probabilities must be finite and in [0, 1]")

        output_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = output_dir / "candidate_pipeline.joblib"
        joblib.dump({"preprocessor": prep, "model": model, "config": config}, bundle_path)
        restored = joblib.load(bundle_path)
        restored_risk = _phishing_probability(restored["model"], restored["preprocessor"].transform(X_test))
        np.testing.assert_array_equal(restored_risk, probability)
    submission = pd.DataFrame({"id": ids, "target": probability})
    submission.to_csv(output_dir / "submission.csv", index=False)
    return submission


def export_final_naive_bayes(train, data_dir=DATA_DIR, output_dir=FINAL_NAIVE_BAYES_DIR):
    config = {
        "family": "categorical", "n_bins": BASELINE_BINS, "alpha": BASELINE_ALPHA,
        "hyperlink_pair": FROZEN_HYPERLINK_PAIR, "alpha_pair": BASELINE_ALPHA,
    }
    output_dir = Path(output_dir)
    submission = export_candidate(train, config, data_dir=data_dir, output_dir=output_dir)
    (output_dir / "candidate_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return submission

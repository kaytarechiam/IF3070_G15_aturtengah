import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.preprocessing.splitting import split_dataset

from .config import (
    BASELINE_ALPHA, BASELINE_BINS, CONFIRMATION_FOLD_SEED, FROZEN_HYPERLINK_PAIR, HYPERLINK_CONFIRMATION_DIR,
    MIN_AUC_GAIN,
)
from .utils.naive_bayes import CategoricalNaiveBayes
from .utils.pipeline import _folds, _phishing_probability
from .utils.preprocessing import NaiveBayesBinner


def _ranking_loss(labels, scores):
    loss = np.empty(len(labels))
    for label in (0, 1):
        own = labels == label
        opposing = np.sort(scores[~own])
        values = scores[own]
        below = np.searchsorted(opposing, values, side="left")
        through = np.searchsorted(opposing, values, side="right")
        fraction_below = (below + through) / (2 * len(opposing))
        loss[own] = fraction_below if label == 0 else 1 - fraction_below
    return loss


def _predict(X_train, y_train, X_val, **binner_options):
    prep = NaiveBayesBinner(BASELINE_BINS, **binner_options)
    encoded = prep.fit_transform(X_train)
    model = CategoricalNaiveBayes(BASELINE_ALPHA).fit(encoded, y_train, prep.cardinalities_)
    return _phishing_probability(model, prep.transform(X_val)), prep


def run_hyperlink_confirmation(train, output_dir=HYPERLINK_CONFIRMATION_DIR, seed=42, outer_folds=5):
    if seed == CONFIRMATION_FOLD_SEED:
        raise ValueError("Development seed must differ from the confirmation fold seed")
    results, summary = _score_hyperlink_pairs(
        train, seed, CONFIRMATION_FOLD_SEED, outer_folds, (FROZEN_HYPERLINK_PAIR,),
    )
    config = {
        "family": "categorical", "n_bins": BASELINE_BINS, "alpha": BASELINE_ALPHA,
        "hyperlink_pair": FROZEN_HYPERLINK_PAIR, "development_seed": seed,
        "fold_seed": CONFIRMATION_FOLD_SEED, "outer_folds": outer_folds,
        "minimum_mean_auc_gain": MIN_AUC_GAIN,
        "passes_local_rule": bool(summary.loc[FROZEN_HYPERLINK_PAIR, "passes_local_rule"]),
    }
    _write_hyperlink_results(results, summary, config, output_dir)
    return results, summary, config


def _score_hyperlink_pairs(train, development_seed, fold_seed, outer_folds, flags):
    X, _, y, _ = split_dataset(train, task="classification", random_state=development_seed)
    rows = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, fold_seed), start=1):
            X_train, y_train, X_val, y_val = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
            labels = y_val.to_numpy()
            safe_zero = (labels == 0) & X_val["jumlah_hyperlink"].eq(0).to_numpy()
            for flag in (None, *flags):
                risk, prep = _predict(X_train, y_train, X_val, hyperlink_pair=flag)
                auc = roc_auc_score(y_val, risk)
                if flag is None:
                    baseline = auc
                rows.append({
                    "fold": fold, "variant": flag or "baseline", "roc_auc": auc,
                    "delta_vs_baseline": auc - baseline, "n_features": len(prep.cardinalities_),
                    "safe_zero_rows": int(safe_zero.sum()),
                    "safe_zero_loss_sum": float(_ranking_loss(labels, risk)[safe_zero].sum()),
                })

    results = pd.DataFrame(rows)
    summary = results.groupby("variant", sort=False).agg(
        mean_auc=("roc_auc", "mean"),
        mean_delta=("delta_vs_baseline", "mean"),
        wins=("delta_vs_baseline", lambda values: int(values.gt(0).sum())),
        safe_zero_rows=("safe_zero_rows", "sum"),
        safe_zero_loss_sum=("safe_zero_loss_sum", "sum"),
    )
    summary["safe_zero_ranking_loss"] = summary["safe_zero_loss_sum"] / summary["safe_zero_rows"]
    largest_gain = results.groupby("variant")["delta_vs_baseline"].max().clip(lower=0)
    summary["mean_delta_without_best_fold"] = (summary["mean_delta"] * outer_folds - largest_gain) / (outer_folds - 1)
    summary["passes_local_rule"] = (
        summary["mean_delta"].ge(MIN_AUC_GAIN)
        & summary["wins"].gt(outer_folds / 2)
        & summary["mean_delta_without_best_fold"].gt(0)
    )
    return results, summary


def _write_hyperlink_results(results, summary, config, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv")
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

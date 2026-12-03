import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from src.preprocessing.splitting import split_dataset

from .config import (
    BASELINE_ALPHA, BASELINE_BINS, CLEANING_VARIANTS, CONFIRMATION_FOLD_SEED, FROZEN_HYPERLINK_PAIR,
    KDB_CLEANING_DIR, KDB_OUTPUT_DIR, KDB_WEIGHTED_PARENTS_DIR, MEDIAN_COLUMNS, MIN_AUC_GAIN, M_ESTIMATE,
    PARENT_GRID, PIC4_CLEANING_CONFIGS, REFERENCE_WEIGHT_PENALTY, SELECTED_KDB_CLEANING,
)
from .utils.kdb import KDependenceBayes
from .utils.naive_bayes import CategoricalNaiveBayes
from .utils.pipeline import _folds, _kdb_components, _oof_weight_inputs, _phishing_probability, _weighted_scores
from .utils.preprocessing import NaiveBayesBinner


def run_kdb_comparison(train, output_dir=KDB_OUTPUT_DIR, seed=42, outer_folds=5):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    rows = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            prep = NaiveBayesBinner(BASELINE_BINS, hyperlink_pair=FROZEN_HYPERLINK_PAIR)
            X_train = prep.fit_transform(X.iloc[tr])
            X_val = prep.transform(X.iloc[va])
            y_train, y_val = y.iloc[tr], y.iloc[va]
            models = [
                ("categorical_nb_final", CategoricalNaiveBayes(BASELINE_ALPHA)),
                *((f"kdb_{k}", KDependenceBayes(k, BASELINE_ALPHA, M_ESTIMATE)) for k in PARENT_GRID),
            ]
            for name, model in models:
                model.fit(X_train, y_train, prep.cardinalities_)
                risk = _phishing_probability(model, X_val)
                auc = roc_auc_score(y_val, risk)
                if name == "categorical_nb_final":
                    baseline = auc
                rows.append({
                    "fold": fold, "variant": name, "roc_auc": auc, "delta_vs_final_nb": auc - baseline,
                    "average_precision": average_precision_score(y_val, risk),
                })

    results = pd.DataFrame(rows)
    summary = results.groupby("variant", sort=False).agg(
        mean_auc=("roc_auc", "mean"),
        mean_delta_vs_final_nb=("delta_vs_final_nb", "mean"),
        wins_vs_final_nb=("delta_vs_final_nb", lambda delta: int(delta.gt(0).sum())),
        mean_average_precision=("average_precision", "mean"),
    )
    config = {
        "n_bins": BASELINE_BINS, "alpha": BASELINE_ALPHA, "hyperlink_pair": FROZEN_HYPERLINK_PAIR,
        "k_values": list(PARENT_GRID), "m_estimate": M_ESTIMATE,
        "development_seed": seed, "fold_seed": CONFIRMATION_FOLD_SEED, "outer_folds": outer_folds,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv")
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary


def run_kdb_weighted_parents(train, output_dir=KDB_WEIGHTED_PARENTS_DIR, seed=42, outer_folds=5, inner_folds=3):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    rows = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            X_train, y_train, X_val, y_val = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
            for k in (3, 5):
                oof, priors = _oof_weight_inputs(X_train, y_train, inner_folds, CONFIRMATION_FOLD_SEED + fold, k=k)
                features, prior = _kdb_components(X_train, y_train, X_val, k=k)
                weighted = _weighted_scores(
                    oof, priors, y_train, features, prior, y_val, (REFERENCE_WEIGHT_PENALTY,),
                )[REFERENCE_WEIGHT_PENALTY]
                plain = prior + features.sum(axis=1)
                plain_auc = roc_auc_score(y_val, plain)
                rows.append({
                    "fold": fold, "k": k, "unweighted_auc": plain_auc, "weighted_auc": weighted["roc_auc"],
                    "gain_from_weighting": weighted["roc_auc"] - plain_auc,
                    "unweighted_log_loss": log_loss(y_val, np.exp(-np.logaddexp(0, -plain))),
                    "weighted_log_loss": weighted["log_loss"],
                })

    results = pd.DataFrame(rows)
    reference = results.loc[results["k"].eq(3)].set_index("fold")["weighted_auc"]
    results["weighted_delta_vs_k3"] = results["weighted_auc"] - results["fold"].map(reference)
    summary = results.groupby("k").agg(
        unweighted_mean_auc=("unweighted_auc", "mean"),
        weighted_mean_auc=("weighted_auc", "mean"),
        mean_gain_from_weighting=("gain_from_weighting", "mean"),
        weighted_mean_delta_vs_k3=("weighted_delta_vs_k3", "mean"),
        weighted_wins_vs_k3=("weighted_delta_vs_k3", lambda delta: int(delta.gt(1e-12).sum())),
        weighted_mean_log_loss=("weighted_log_loss", "mean"),
    )
    summary["passes_local_rule"] = (
        summary["weighted_mean_delta_vs_k3"].ge(MIN_AUC_GAIN)
        & summary["weighted_wins_vs_k3"].gt(outer_folds / 2)
    )
    config = {
        "n_bins": 16, "alpha": BASELINE_ALPHA, "m_estimate": M_ESTIMATE,
        "k_values": [3, 5], "reference_k": 3, "penalty_toward_one": REFERENCE_WEIGHT_PENALTY,
        "hyperlink_pair": FROZEN_HYPERLINK_PAIR, "development_seed": seed,
        "fold_seed": CONFIRMATION_FOLD_SEED, "outer_folds": outer_folds,
        "weight_oof_folds": inner_folds, "minimum_mean_auc_gain": MIN_AUC_GAIN,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv")
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary


def run_kdb_cleaning(train, output_dir=KDB_CLEANING_DIR, seed=42, outer_folds=5, inner_folds=3):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    rows = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            X_train, y_train = X.iloc[tr], y.iloc[tr]
            for variant in CLEANING_VARIANTS:
                oof, priors = _oof_weight_inputs(
                    X_train, y_train, inner_folds, CONFIRMATION_FOLD_SEED + fold, k=5, cleaning=variant,
                )
                features, prior = _kdb_components(X_train, y_train, X.iloc[va], k=5, cleaning=variant)
                metrics = _weighted_scores(
                    oof, priors, y_train, features, prior, y.iloc[va], (REFERENCE_WEIGHT_PENALTY,),
                )[REFERENCE_WEIGHT_PENALTY]
                rows.append({"fold": fold, "variant": variant, "n_features": features.shape[1], **metrics})

    results = pd.DataFrame(rows)
    reference = results.loc[results["variant"].eq(CLEANING_VARIANTS[0])].set_index("fold")
    results["auc_delta"] = results["roc_auc"] - results["fold"].map(reference["roc_auc"])
    results["log_loss_delta"] = results["log_loss"] - results["fold"].map(reference["log_loss"])
    summary = results.groupby("variant", sort=False).agg(
        mean_auc=("roc_auc", "mean"),
        mean_log_loss=("log_loss", "mean"),
        mean_auc_delta=("auc_delta", "mean"),
        auc_wins=("auc_delta", lambda delta: int(delta.gt(1e-12).sum())),
        auc_ties=("auc_delta", lambda delta: int(delta.abs().le(1e-12).sum())),
        auc_losses=("auc_delta", lambda delta: int(delta.lt(-1e-12).sum())),
    )
    summary["passes_local_rule"] = summary["mean_auc_delta"].ge(MIN_AUC_GAIN) & summary["auc_wins"].gt(outer_folds / 2)
    config = {
        "variants": list(CLEANING_VARIANTS), "reference_variant": CLEANING_VARIANTS[0],
        "selected_variant": SELECTED_KDB_CLEANING,
        "median_columns": list(MEDIAN_COLUMNS),
        "pic4_config": PIC4_CLEANING_CONFIGS,
        "k": 5, "n_bins": 16, "alpha": BASELINE_ALPHA, "m_estimate": M_ESTIMATE,
        "penalty_toward_one": REFERENCE_WEIGHT_PENALTY, "hyperlink_pair": FROZEN_HYPERLINK_PAIR,
        "development_seed": seed, "fold_seed": CONFIRMATION_FOLD_SEED,
        "outer_folds": outer_folds, "weight_oof_folds": inner_folds, "minimum_mean_auc_gain": MIN_AUC_GAIN,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv")
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.preprocessing.splitting import split_dataset

from .config import (
    BASELINE_ALPHA, CONFIRMATION_FOLD_SEED, FINAL_KDB_PENALTY, FROZEN_HYPERLINK_PAIR, GREEDY_BIN_GRID,
    GREEDY_PENALTY_GRID, KDB_GREEDY_DIR, KDB_GRID_DIR, KDB_WEIGHT_PENALTY_DIR, MIN_AUC_GAIN, M_ESTIMATE,
    PIC4_CLEANING_CONFIGS, REFERENCE_WEIGHT_PENALTY, SELECTED_KDB_BINS, SELECTED_KDB_CLEANING,
    WEIGHT_PENALTY, WEIGHT_PENALTY_GRID,
)
from .utils.pipeline import _folds, _kdb_components, _oof_weight_inputs, _pic4_weight_inputs, _weighted_scores


def run_kdb_weight_penalty(
    train, output_dir=KDB_WEIGHT_PENALTY_DIR, seed=42, outer_folds=5, inner_folds=3, weight_oof_folds=3,
):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    rows, inner_rows = [], []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            X_outer, y_outer = X.iloc[tr], y.iloc[tr]
            outer_oof = np.empty((len(tr), X.shape[1] - 1))
            outer_priors = np.empty(len(tr))
            fold_rows = []
            for inner_fold, (it, iv) in enumerate(
                _folds(y_outer, inner_folds, CONFIRMATION_FOLD_SEED + fold), start=1,
            ):
                X_inner, y_inner = X_outer.iloc[it], y_outer.iloc[it]
                inner_oof, inner_priors = _oof_weight_inputs(
                    X_inner, y_inner, weight_oof_folds, CONFIRMATION_FOLD_SEED + 100 * fold + inner_fold,
                )
                eval_x, eval_prior = _kdb_components(X_inner, y_inner, X_outer.iloc[iv])
                outer_oof[iv], outer_priors[iv] = eval_x, eval_prior
                scores = _weighted_scores(
                    inner_oof, inner_priors, y_inner, eval_x, eval_prior, y_outer.iloc[iv], WEIGHT_PENALTY_GRID,
                )
                fold_rows.extend({
                    "outer_fold": fold, "inner_fold": inner_fold, "penalty": penalty, **metrics,
                } for penalty, metrics in scores.items())

            means = pd.DataFrame(fold_rows).groupby("penalty")["roc_auc"].mean()
            selected = max(WEIGHT_PENALTY_GRID, key=lambda p: (means[p], p == WEIGHT_PENALTY, p))
            eval_x, eval_prior = _kdb_components(X_outer, y_outer, X.iloc[va])
            scores = _weighted_scores(
                outer_oof, outer_priors, y_outer, eval_x, eval_prior, y.iloc[va],
                tuple(dict.fromkeys((WEIGHT_PENALTY, selected))),
            )
            baseline, tuned = scores[WEIGHT_PENALTY], scores[selected]
            rows.append({
                "fold": fold, "selected_penalty": selected, "inner_mean_auc": means[selected],
                "frozen_auc": baseline["roc_auc"], "tuned_auc": tuned["roc_auc"],
                "delta_vs_frozen": tuned["roc_auc"] - baseline["roc_auc"],
                "frozen_log_loss": baseline["log_loss"], "tuned_log_loss": tuned["log_loss"],
            })
            inner_rows.extend(fold_rows)

    results = pd.DataFrame(rows)
    delta = results["delta_vs_frozen"]
    gain, wins = float(delta.mean()), int(delta.gt(1e-12).sum())
    summary = {
        "frozen_mean_auc": float(results["frozen_auc"].mean()),
        "tuned_mean_auc": float(results["tuned_auc"].mean()),
        "mean_delta_vs_frozen": gain, "wins": wins,
        "ties": int(delta.abs().le(1e-12).sum()), "losses": int(delta.lt(-1e-12).sum()),
        "frozen_mean_log_loss": float(results["frozen_log_loss"].mean()),
        "tuned_mean_log_loss": float(results["tuned_log_loss"].mean()),
        "passes_local_rule": gain >= MIN_AUC_GAIN and wins > outer_folds / 2,
    }
    config = {
        "n_bins": 16, "alpha": BASELINE_ALPHA, "k": 3, "m_estimate": M_ESTIMATE,
        "hyperlink_pair": FROZEN_HYPERLINK_PAIR, "penalty_grid": list(WEIGHT_PENALTY_GRID),
        "frozen_penalty": WEIGHT_PENALTY, "optimizer": "projected NumPy Adam",
        "optimizer_steps": 400, "optimizer_learning_rate": 0.03,
        "development_seed": seed, "fold_seed": CONFIRMATION_FOLD_SEED, "outer_folds": outer_folds,
        "inner_folds": inner_folds, "weight_oof_folds": weight_oof_folds, "minimum_mean_auc_gain": MIN_AUC_GAIN,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_grid_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "cv_summary.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary


def run_kdb_greedy(train, output_dir=KDB_GREEDY_DIR, seed=42, outer_folds=5, inner_folds=3, weight_oof_folds=3):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    inner_rows, rows = [], []
    frozen_bins, frozen_penalty = SELECTED_KDB_BINS, REFERENCE_WEIGHT_PENALTY
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            X_train, y_train = X.iloc[tr], y.iloc[tr]
            inner_parts = _folds(y_train, inner_folds, CONFIRMATION_FOLD_SEED + fold)
            inputs_by_bin, scores_by_bin = {}, {}
            for n_bins in GREEDY_BIN_GRID:
                inputs_by_bin[n_bins] = [
                    _pic4_weight_inputs(
                        X_train.iloc[it], y_train.iloc[it], X_train.iloc[iv], y_train.iloc[iv],
                        n_bins, weight_oof_folds, CONFIRMATION_FOLD_SEED + 100 * fold + inner_fold,
                    )
                    for inner_fold, (it, iv) in enumerate(inner_parts, start=1)
                ]
                scores_by_bin[n_bins] = [
                    _weighted_scores(*inputs, (frozen_penalty,))[frozen_penalty]
                    for inputs in inputs_by_bin[n_bins]
                ]
                inner_rows.extend(
                    {"outer_fold": fold, "inner_fold": i, "stage": "bins", "n_bins": n_bins,
                     "penalty": frozen_penalty, **metrics}
                    for i, metrics in enumerate(scores_by_bin[n_bins], start=1)
                )

            chosen_bins = max(GREEDY_BIN_GRID, key=lambda b: np.mean([s["roc_auc"] for s in scores_by_bin[b]]))
            scores_by_penalty = {frozen_penalty: scores_by_bin[chosen_bins]}
            alternatives = tuple(p for p in GREEDY_PENALTY_GRID if p != frozen_penalty)
            alternative_scores = [
                _weighted_scores(*inputs, alternatives) for inputs in inputs_by_bin[chosen_bins]
            ]
            scores_by_penalty.update({p: [s[p] for s in alternative_scores] for p in alternatives})
            chosen_penalty = max(
                GREEDY_PENALTY_GRID, key=lambda p: np.mean([s["roc_auc"] for s in scores_by_penalty[p]]),
            )
            inner_rows.extend(
                {"outer_fold": fold, "inner_fold": i, "stage": "penalty", "n_bins": chosen_bins,
                 "penalty": penalty, **metrics}
                for penalty, scores in scores_by_penalty.items()
                for i, metrics in enumerate(scores, start=1)
            )

            outer_scores = {}
            for n_bins in dict.fromkeys((frozen_bins, chosen_bins)):
                penalties = tuple(dict.fromkeys(
                    p for b, p in ((frozen_bins, frozen_penalty), (chosen_bins, chosen_penalty)) if b == n_bins
                ))
                inputs = _pic4_weight_inputs(
                    X_train, y_train, X.iloc[va], y.iloc[va], n_bins, weight_oof_folds, CONFIRMATION_FOLD_SEED + fold,
                )
                outer_scores[n_bins] = _weighted_scores(*inputs, penalties)
            frozen = outer_scores[frozen_bins][frozen_penalty]
            tuned = outer_scores[chosen_bins][chosen_penalty]
            rows.append({
                "fold": fold, "selected_n_bins": chosen_bins, "selected_penalty": chosen_penalty,
                "frozen_auc": frozen["roc_auc"], "tuned_auc": tuned["roc_auc"],
                "delta_vs_frozen": tuned["roc_auc"] - frozen["roc_auc"],
                "frozen_log_loss": frozen["log_loss"], "tuned_log_loss": tuned["log_loss"],
            })

    results = pd.DataFrame(rows)
    delta = results["delta_vs_frozen"]
    gain, wins = float(delta.mean()), int(delta.gt(1e-12).sum())
    summary = {
        "frozen_mean_auc": float(results["frozen_auc"].mean()),
        "tuned_mean_auc": float(results["tuned_auc"].mean()),
        "mean_delta_vs_frozen": gain, "wins": wins,
        "ties": int(delta.abs().le(1e-12).sum()), "losses": int(delta.lt(-1e-12).sum()),
        "frozen_mean_log_loss": float(results["frozen_log_loss"].mean()),
        "tuned_mean_log_loss": float(results["tuned_log_loss"].mean()),
        "passes_local_rule": gain >= MIN_AUC_GAIN and wins > outer_folds / 2,
    }
    config = {
        "search_order": ["n_bins", "penalty"], "bin_grid": list(GREEDY_BIN_GRID),
        "penalty_grid": list(GREEDY_PENALTY_GRID),
        "frozen_bins": frozen_bins, "frozen_penalty": frozen_penalty,
        "cleaning": SELECTED_KDB_CLEANING, "pic4_config": PIC4_CLEANING_CONFIGS[SELECTED_KDB_CLEANING],
        "k": 5, "alpha": BASELINE_ALPHA, "m_estimate": M_ESTIMATE, "hyperlink_pair": FROZEN_HYPERLINK_PAIR,
        "development_seed": seed, "fold_seed": CONFIRMATION_FOLD_SEED,
        "outer_folds": outer_folds, "inner_folds": inner_folds, "weight_oof_folds": weight_oof_folds,
        "minimum_mean_auc_gain": MIN_AUC_GAIN,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_grid_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "cv_summary.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary


def _select_grid_settings(mean_aucs):
    frozen = (SELECTED_KDB_BINS, REFERENCE_WEIGHT_PENALTY)
    best_bins = max(GREEDY_BIN_GRID, key=lambda bins: mean_aucs[bins, frozen[1]])
    greedy_penalty = max(GREEDY_PENALTY_GRID, key=lambda penalty: mean_aucs[best_bins, penalty])
    grid = ((bins, penalty) for bins in GREEDY_BIN_GRID for penalty in GREEDY_PENALTY_GRID)
    return {"frozen": frozen, "greedy": (best_bins, greedy_penalty), "grid": max(grid, key=mean_aucs.get)}


def run_kdb_grid(train, output_dir=KDB_GRID_DIR, seed=42, outer_folds=5, inner_folds=3, weight_oof_folds=3):
    X, _, y, _ = split_dataset(train, task="classification", random_state=seed)
    rows, inner_rows = [], []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(_folds(y, outer_folds, CONFIRMATION_FOLD_SEED), start=1):
            X_train, y_train = X.iloc[tr], y.iloc[tr]
            inner_parts = _folds(y_train, inner_folds, CONFIRMATION_FOLD_SEED + fold)
            means = {}
            for n_bins in GREEDY_BIN_GRID:
                fold_scores = []
                for i, (it, iv) in enumerate(inner_parts, start=1):
                    inputs = _pic4_weight_inputs(
                        X_train.iloc[it], y_train.iloc[it], X_train.iloc[iv], y_train.iloc[iv],
                        n_bins, weight_oof_folds, CONFIRMATION_FOLD_SEED + 100 * fold + i,
                    )
                    scores = _weighted_scores(*inputs, GREEDY_PENALTY_GRID)
                    fold_scores.append(scores)
                    inner_rows.extend(
                        {"outer_fold": fold, "inner_fold": i, "n_bins": n_bins, "penalty": penalty, **metrics}
                        for penalty, metrics in scores.items()
                    )
                means.update({
                    (n_bins, p): np.mean([scores[p]["roc_auc"] for scores in fold_scores])
                    for p in GREEDY_PENALTY_GRID
                })

            settings = _select_grid_settings(means)
            row = {"fold": fold}
            for n_bins in dict.fromkeys(b for b, _ in settings.values()):
                variants = [(name, p) for name, (b, p) in settings.items() if b == n_bins]
                inputs = _pic4_weight_inputs(
                    X_train, y_train, X.iloc[va], y.iloc[va], n_bins, weight_oof_folds, CONFIRMATION_FOLD_SEED + fold,
                )
                scores = _weighted_scores(*inputs, tuple(dict.fromkeys(p for _, p in variants)))
                for name, penalty in variants:
                    row.update({f"{name}_n_bins": n_bins, f"{name}_penalty": penalty,
                                f"{name}_auc": scores[penalty]["roc_auc"], f"{name}_log_loss": scores[penalty]["log_loss"]})
            rows.append(row)

    results = pd.DataFrame(rows)
    summary = {f"{name}_mean_{metric}": float(results[f"{name}_{metric}"].mean())
               for name in ("frozen", "greedy", "grid") for metric in ("auc", "log_loss")}
    for reference in ("frozen", "greedy"):
        delta = results["grid_auc"] - results[f"{reference}_auc"]
        results[f"grid_delta_vs_{reference}"] = delta
        gain, wins = float(delta.mean()), int(delta.gt(1e-12).sum())
        summary.update({
            f"mean_delta_vs_{reference}": gain,
            f"wins_vs_{reference}": wins,
            f"ties_vs_{reference}": int(delta.abs().le(1e-12).sum()),
            f"losses_vs_{reference}": int(delta.lt(-1e-12).sum()),
        })
    summary["passes_local_rule"] = (
        summary["mean_delta_vs_frozen"] >= MIN_AUC_GAIN and summary["wins_vs_frozen"] > outer_folds / 2
    )
    config = {
        "bin_grid": list(GREEDY_BIN_GRID), "penalty_grid": list(GREEDY_PENALTY_GRID),
        "frozen_bins": SELECTED_KDB_BINS, "frozen_penalty": REFERENCE_WEIGHT_PENALTY,
        "final_choice": {"n_bins": SELECTED_KDB_BINS, "penalty": FINAL_KDB_PENALTY},
        "cleaning": SELECTED_KDB_CLEANING, "pic4_config": PIC4_CLEANING_CONFIGS[SELECTED_KDB_CLEANING],
        "k": 5, "alpha": BASELINE_ALPHA, "m_estimate": M_ESTIMATE, "hyperlink_pair": FROZEN_HYPERLINK_PAIR,
        "development_seed": seed, "fold_seed": CONFIRMATION_FOLD_SEED,
        "outer_folds": outer_folds, "inner_folds": inner_folds, "weight_oof_folds": weight_oof_folds,
        "minimum_mean_auc_gain": MIN_AUC_GAIN,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_grid_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "cv_summary.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return results, summary

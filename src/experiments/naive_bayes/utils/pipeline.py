import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..config import BASELINE_ALPHA, FINAL_KDB_K, FROZEN_HYPERLINK_PAIR, M_ESTIMATE, SELECTED_KDB_BINS, SELECTED_KDB_CLEANING
from .kdb import KDependenceBayes, fit_log_likelihood_weights
from .naive_bayes import CategoricalNaiveBayes
from .preprocessing import NaiveBayesBinner, _clean_kdb_pair


def _phishing_probability(model, X):
    column = np.flatnonzero(model.classes_ == 1).item()
    return model.predict_proba(X)[:, column]


def _folds(y, n_splits, seed):
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y))


def fit_categorical(prep, X_train, y_train, alpha, alpha_pair=None):
    model = CategoricalNaiveBayes(alpha)
    alphas = None
    if alpha_pair is not None:
        if not prep.hyperlink_pair or prep.pair_indices_ is None:
            raise ValueError("alpha_pair requires hyperlink pairing")
        first, second = prep.pair_indices_
        alphas = np.full(len(prep.cardinalities_), alpha, dtype=float)
        alphas[first - int(second < first)] = alpha_pair
    return model.fit(X_train, y_train, prep.cardinalities_, feature_alphas=alphas)


def _kdb_components(X_train, y_train, X_eval, *, k=3, cleaning="separate_missing", n_bins=SELECTED_KDB_BINS):
    X_train, X_eval = _clean_kdb_pair(X_train, X_eval, cleaning)
    prep = NaiveBayesBinner(n_bins, hyperlink_pair=FROZEN_HYPERLINK_PAIR)
    train_codes = prep.fit_transform(X_train)
    eval_codes = prep.transform(X_eval)
    model = KDependenceBayes(k, BASELINE_ALPHA, M_ESTIMATE).fit(train_codes, y_train, prep.cardinalities_)
    return (
        model.feature_log_odds(eval_codes),
        model.log_priors_[1] - model.log_priors_[0],
    )


def _oof_weight_inputs(X, y, n_folds, seed, *, k=3, cleaning="separate_missing", n_bins=SELECTED_KDB_BINS):
    components = None
    priors = np.empty(len(X))
    for tr, va in _folds(y, n_folds, seed):
        features, prior = _kdb_components(X.iloc[tr], y.iloc[tr], X.iloc[va], k=k, cleaning=cleaning, n_bins=n_bins)
        if components is None:
            components = np.empty((len(X), features.shape[1]))
        components[va], priors[va] = features, prior
    return components, priors


def _weighted_scores(oof, priors, labels, eval_components, eval_prior, eval_labels, penalties):
    scores = {}
    for penalty in penalties:
        weights, bias = fit_log_likelihood_weights(oof, priors, labels, penalty=penalty)
        logits = eval_prior + eval_components @ weights + bias
        scores[penalty] = {
            "roc_auc": roc_auc_score(eval_labels, logits),
            "log_loss": log_loss(eval_labels, np.exp(-np.logaddexp(0, -logits))),
        }
    return scores


def _pic4_weight_inputs(X_train, y_train, X_eval, y_eval, n_bins, n_folds, seed):
    settings = {"k": FINAL_KDB_K, "cleaning": SELECTED_KDB_CLEANING, "n_bins": n_bins}
    oof, priors = _oof_weight_inputs(X_train, y_train, n_folds, seed, **settings)
    features, prior = _kdb_components(X_train, y_train, X_eval, **settings)
    return oof, priors, y_train, features, prior, y_eval

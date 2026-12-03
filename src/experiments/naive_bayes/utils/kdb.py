import numpy as np

from .naive_bayes import CategoricalNaiveBayes


def _mutual_information(a, b, a_size, b_size):
    table = np.bincount(a * b_size + b, minlength=a_size * b_size).reshape(a_size, b_size)
    i, j = table.nonzero()
    total = len(a)
    cells = table[i, j]
    independent = table.sum(axis=1)[i] * table.sum(axis=0)[j]
    return np.sum((cells / total) * np.log(total * cells / independent))


def _lookup(keys, counts, query):
    idx = np.searchsorted(keys, query)
    present = idx < len(keys)
    present[present] &= keys[idx[present]] == query[present]
    found = np.zeros(len(query), dtype=int)
    found[present] = counts[idx[present]]
    return found


class KDependenceBayes(CategoricalNaiveBayes):
    def __init__(self, k=1, alpha=0.01, m_estimate=100.0):
        super().__init__(alpha)
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("k must be a nonnegative integer")
        if not np.isfinite(m_estimate) or m_estimate <= 0:
            raise ValueError("m_estimate must be finite and positive")
        self.k = k
        self.m_estimate = m_estimate

    def _parent_keys(self, X, parents):
        keys = np.zeros(len(X), dtype=np.int64)
        for col in parents:
            keys = keys * self.cardinalities_[col] + X[:, col]
        return keys

    def fit(self, X, y, cardinalities):
        super().fit(X, y, cardinalities)
        X = self._categories(X, self.cardinalities_)
        y = np.asarray(y)
        sizes = self.cardinalities_
        self.parents_ = [()] * X.shape[1]
        self.context_tables_ = [[] for _ in sizes]
        if not self.k:
            return self

        class_ids = np.searchsorted(self.classes_, y)
        groups = [X[class_ids == i] for i in range(len(self.classes_))]
        ranking = sorted(
            range(X.shape[1]),
            key=lambda col: -_mutual_information(X[:, col], class_ids, sizes[col], len(groups)),
        )
        for pos, col in enumerate(ranking):
            def cmi(parent):
                return sum(
                    len(g) / len(X) * _mutual_information(g[:, col], g[:, parent], sizes[col], sizes[parent])
                    for g in groups
                )

            parents = tuple(sorted(ranking[:pos], key=cmi, reverse=True)[:self.k])
            self.parents_[col] = parents
            for count in range(1, len(parents) + 1):
                tables = []
                for g in groups:
                    context = self._parent_keys(g, parents[:count])
                    tables.append((
                        *np.unique(context, return_counts=True),
                        *np.unique(context * sizes[col] + g[:, col], return_counts=True),
                    ))
                self.context_tables_[col].append(tables)
        return self

    def _scores(self, X):
        if not hasattr(self, "cardinalities_"):
            raise ValueError("Call fit before predicting")
        if not self.k:
            return super()._scores(X)
        X = self._categories(X, self.cardinalities_)
        scores = np.tile(self.log_priors_, (len(X), 1))
        for feature_scores in self._feature_log_likelihoods(X):
            scores += feature_scores
        return scores

    def _feature_log_likelihoods(self, X):
        for col, tables in enumerate(self.context_tables_):
            marginal = self.log_likelihoods_[col][:, X[:, col]].T
            if not tables:
                yield marginal
                continue
            probabilities = np.exp(marginal)
            for depth, level in enumerate(tables, start=1):
                m = self.m_estimate
                context = self._parent_keys(X, self.parents_[col][:depth])
                joint = context * self.cardinalities_[col] + X[:, col]
                for c, (ctx_keys, ctx_counts, joint_keys, joint_counts) in enumerate(level):
                    n_context = _lookup(ctx_keys, ctx_counts, context)
                    n_joint = _lookup(joint_keys, joint_counts, joint)
                    p = probabilities[:, c]
                    observed = n_context > 0
                    p[observed] = (n_joint[observed] + m * p[observed]) / (n_context[observed] + m)
            yield np.log(probabilities)

    def feature_log_odds(self, X):
        if not hasattr(self, "cardinalities_"):
            raise ValueError("Call fit before predicting")
        if len(self.classes_) != 2:
            raise ValueError("Feature log odds require binary classification")
        X = self._categories(X, self.cardinalities_)
        return np.column_stack([scores[:, 1] - scores[:, 0] for scores in self._feature_log_likelihoods(X)])

def fit_log_likelihood_weights(features, prior, y, *, penalty=0.01, steps=400):
    features = np.asarray(features, dtype=float)
    prior = np.asarray(prior, dtype=float)
    y = np.asarray(y)
    if (
        features.ndim != 2 or not features.size or prior.shape != (len(features),)
        or y.shape != prior.shape or not np.isin(y, [0, 1]).all()
        or not np.isfinite(features).all() or not np.isfinite(prior).all()
        or not np.isfinite(penalty) or penalty <= 0 or steps < 1
    ):
        raise ValueError("Weight fitting requires finite binary OOF data and positive regularization")

    weights = np.ones(features.shape[1])
    bias = 0.0
    first = np.zeros(len(weights) + 1)
    second = np.zeros_like(first)
    for step in range(1, steps + 1):
        logits = prior + features @ weights + bias
        error = np.exp(-np.logaddexp(0, -logits)) - y
        gradient = np.r_[features.T @ error / len(y) + 2 * penalty * (weights - 1), error.mean()]
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        update = 0.03 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        weights = np.maximum(0, weights - update[:-1])
        bias -= update[-1]
    return weights, float(bias)

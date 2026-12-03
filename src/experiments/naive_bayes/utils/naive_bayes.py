import numpy as np


class CategoricalNaiveBayes:
    def __init__(self, alpha=1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = alpha

    @staticmethod
    def _categories(X, cardinalities):
        X = np.asarray(X)
        if (
            X.ndim != 2 or X.shape[1] != len(cardinalities)
            or not np.issubdtype(X.dtype, np.integer)
            or (X < 0).any() or (X >= cardinalities).any()
        ):
            raise ValueError("X must contain integer category codes within the configured cardinalities")
        return X

    def fit(self, X, y, cardinalities, *, feature_alphas=None):
        cardinalities = np.asarray(cardinalities, dtype=int)
        if cardinalities.ndim != 1 or not len(cardinalities) or (cardinalities < 1).any():
            raise ValueError("Provide one positive cardinality per feature")
        X = self._categories(X, cardinalities)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not len(y):
            raise ValueError("y must contain one label per row in a nonempty X")

        alphas = np.full(len(cardinalities), self.alpha, dtype=float)
        if feature_alphas is not None:
            alphas = np.asarray(feature_alphas, dtype=float)
            if alphas.shape != cardinalities.shape or not np.isfinite(alphas).all() or (alphas <= 0).any():
                raise ValueError("feature_alphas must provide a finite positive value per feature")

        self.cardinalities_ = cardinalities.copy()
        self.classes_, class_indices, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.log_priors_ = np.log(counts / len(y))
        self.log_likelihoods_ = []
        for col, (size, alpha) in enumerate(zip(self.cardinalities_, alphas)):
            joint = np.bincount(class_indices * size + X[:, col], minlength=len(counts) * size)
            likelihood = (joint.reshape(len(counts), size) + alpha) / (
                counts[:, None] + alpha * size
            )
            self.log_likelihoods_.append(np.log(likelihood))
        return self

    def _scores(self, X):
        if not hasattr(self, "cardinalities_"):
            raise ValueError("Call fit before predicting")
        X = self._categories(X, self.cardinalities_)
        scores = np.tile(self.log_priors_, (len(X), 1))
        for col, likelihood in enumerate(self.log_likelihoods_):
            scores += likelihood[:, X[:, col]].T
        return scores

    def predict(self, X):
        return self.classes_[self._scores(X).argmax(axis=1)]

    def predict_proba(self, X):
        scores = self._scores(X)
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

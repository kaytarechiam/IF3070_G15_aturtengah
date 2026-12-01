import numpy as np


class GaussianNaiveBayes:
    """Naive Bayes classifier for numeric features."""

    def __init__(self, var_smoothing=1e-9):
        if not np.isfinite(var_smoothing) or var_smoothing <= 0:
            raise ValueError("var_smoothing must be finite and positive")
        self.var_smoothing = var_smoothing

    @staticmethod
    def _as_matrix(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D feature matrix; impute missing values first")
        return X

    def fit(self, X, y):
        X = self._as_matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or len(y) == 0:
            raise ValueError("y must contain one label per row in a nonempty X")

        # Class priors and maximum-score rule: KNN–Naive Bayes lecture slides,
        # pp. 16–18. For numeric features, use a Gaussian density per class.
        self.classes_, counts = np.unique(y, return_counts=True)
        self.log_priors_ = np.log(counts / len(y))
        grouped = [X[y == label] for label in self.classes_]
        self.means_ = np.array([group.mean(axis=0) for group in grouped])
        epsilon = self.var_smoothing * (X.var(axis=0).max() or 1.0)
        self.variances_ = np.array([group.var(axis=0) for group in grouped]) + epsilon
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "classes_"):
            raise ValueError("Call fit before predicting")
        X = self._as_matrix(X)
        if X.shape[1] != self.means_.shape[1]:
            raise ValueError("X must have the same number of features as the training data")

        scores = []
        for mean, variance, log_prior in zip(self.means_, self.variances_, self.log_priors_):
            log_density = -0.5 * (np.log(2 * np.pi * variance) + (X - mean) ** 2 / variance)
            scores.append(log_prior + log_density.sum(axis=1))
        return np.column_stack(scores)

    def predict(self, X):
        scores = self._joint_log_likelihood(X)
        return self.classes_[scores.argmax(axis=1)]

    def predict_proba(self, X):
        """Return probability columns in classes_ order."""
        scores = self._joint_log_likelihood(X)
        # Subtract the row maximum before exponentiating to avoid underflow.
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

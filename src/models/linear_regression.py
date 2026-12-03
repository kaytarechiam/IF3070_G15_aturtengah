import numpy as np


class LinearRegressorGD:
    def __init__(
        self, *, l1=0.0, l2=0.0, max_iter=300_000, tol=1e-7, accelerated=False
    ):
        if not np.isfinite([l1, l2, tol]).all() or min(l1, l2) < 0 or tol <= 0:
            raise ValueError("Penalties must be nonnegative and tolerance positive.")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")

        self.l1 = l1
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.accelerated = accelerated

    def fit(self, X, y, *, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2 or min(X.shape) == 0 or y.shape != (X.shape[0],):
            raise ValueError("Expected nonempty X with shape (n, p) and y with shape (n,).")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Training inputs must be finite.")

        n_samples, n_features = X.shape
        if sample_weight is None:
            row_weight = np.full(n_samples, 1.0 / n_samples)
        else:
            row_weight = np.asarray(sample_weight, dtype=np.float64)
            if row_weight.shape != (n_samples,) or not np.isfinite(row_weight).all():
                raise ValueError("Expected one finite weight per training row.")

            total_weight = row_weight.sum()
            if (row_weight <= 0).any() or not np.isfinite(total_weight):
                raise ValueError("Sample weights must be positive with a finite sum.")

            row_weight = row_weight / total_weight

        x_mean, y_mean = row_weight @ X, row_weight @ y
        root_weight = np.sqrt(row_weight)
        X_weighted = X - x_mean
        X_weighted *= root_weight[:, None]
        y_weighted = (y - y_mean) * root_weight

        gram = X_weighted.T @ X_weighted
        gram.flat[::n_features + 1] += self.l2
        cross = X_weighted.T @ y_weighted
        curvature = np.linalg.eigvalsh(gram)[-1]
        step = 1.0 / curvature if curvature > 0.0 else 1.0

        weights = np.zeros(n_features)
        point = weights.copy()
        momentum = 1.0
        initial_loss = 0.5 * (y_weighted @ y_weighted)
        history = [initial_loss]

        for iteration in range(1, self.max_iter + 1):
            candidate = point - step * (gram @ point - cross)
            if self.l1:
                candidate = np.sign(candidate) * np.maximum(
                    np.abs(candidate) - step * self.l1, 0.0
                )

            loss = initial_loss + 0.5 * candidate @ (gram @ candidate)
            loss -= cross @ candidate
            loss += self.l1 * np.abs(candidate).sum()
            history.append(loss)

            converged = np.max(np.abs(candidate - point)) / step <= self.tol
            if converged or iteration == self.max_iter:
                break

            if self.accelerated:
                next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2))
                point = candidate + (momentum - 1.0) / next_momentum * (candidate - weights)
                momentum = next_momentum
            else:
                point = candidate
            weights = candidate

        self.coef_ = candidate
        self.intercept_ = float(y_mean - x_mean @ candidate)
        self.n_iter_ = iteration
        self.converged_ = bool(converged)
        self.loss_history_ = np.asarray(history)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit the model before predicting.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef_.size or not np.isfinite(X).all():
            raise ValueError("Prediction inputs must be finite and match the training features.")
        return X @ self.coef_ + self.intercept_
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

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2 or min(X.shape) == 0 or y.shape != (X.shape[0],):
            raise ValueError("Expected nonempty X with shape (n, p) and y with shape (n,).")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Training inputs must be finite.")

        n_samples, n_features = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        X_centered, y_centered = X - x_mean, y - y_mean

        gram = X_centered.T @ X_centered / n_samples
        gram.flat[::n_features + 1] += self.l2
        cross = X_centered.T @ y_centered / n_samples
        curvature = np.linalg.eigvalsh(gram)[-1]
        step = 1.0 / curvature if curvature > 0.0 else 1.0

        weights = np.zeros(n_features)
        point = weights.copy()
        momentum = 1.0
        initial_loss = 0.5 * np.mean(y_centered ** 2)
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
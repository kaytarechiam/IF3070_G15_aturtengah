import numpy as np


class KNN:
    def __init__(self, k=3, p=2):
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if not np.isfinite(p) or p < 1:
            raise ValueError("p must be at least 1")

        self.k = k
        self.p = p

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train)

        if X_train.ndim != 2 or y_train.ndim != 1:
            raise ValueError("Invalid data dimensions")
        if len(X_train) != len(y_train):
            raise ValueError("Training data and labels must match")
        if len(X_train) < self.k or X_train.shape[1] == 0:
            raise ValueError("Invalid training size")
        if not np.isfinite(X_train).all():
            raise ValueError("Invalid feature values")
        if not np.isin(y_train, [0, 1]).all():
            raise ValueError("Labels must be 0 or 1")

        self.X_train = X_train
        self.y_train = y_train.astype(int)

        return self

    def minkowski_distance(self, A, B):
        selisih = A - B
        absolut = np.abs(selisih)
        pangkat = absolut ** self.p
        jumlah = np.sum(pangkat, axis=-1)

        return jumlah ** (1 / self.p)

    def _neighbor_labels(self, X_new):
        distances = self.minkowski_distance(
            self.X_train, X_new
        )
        sorted_indices = np.argsort(
            distances, kind="stable"
        )
        nearest_indices = sorted_indices[:self.k]
        return self.y_train[nearest_indices]

    def neighbor_labels(self, X):
        if not hasattr(self, "X_train"):
            raise ValueError("Model must be fitted first")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be two dimensional")
        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Number of features must match")
        if not np.isfinite(X).all():
            raise ValueError("Invalid feature values")

        neighbors = []

        for data in X:
            labels = self._neighbor_labels(data)
            neighbors.append(labels)
        return np.array(
            neighbors, dtype=int
        ).reshape(len(X), self.k)

    def predict(self, X):
        neighbors = self.neighbor_labels(X)
        votes = np.sum(neighbors, axis=1)
        predictions = (votes > self.k / 2).astype(int)

        return predictions
    

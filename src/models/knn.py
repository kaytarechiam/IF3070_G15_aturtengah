import numpy as np


class KNN:
    """KNN dengan Minkowski dan voting berbobot jarak. alpha=0: KNN dasar."""
    def __init__(self, k=3, p=2, alpha=0):
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k <= 0:
            raise ValueError('k must be a positive integer')
        if not np.isfinite(p) or p < 1:
            raise ValueError('p must be finite and at least 1')
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError('alpha must be finite and non-negative')
        self.k, self.p, self.alpha = int(k), float(p), float(alpha)

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train)
        if X.ndim != 2 or not X.size or y.ndim != 1 or len(X) != len(y):
            raise ValueError('Invalid training shapes')
        if self.k > len(X):
            raise ValueError('k exceeds training size')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Training data must be finite')
        self.X_train, self.y_train = X.copy(), y.copy()
        self.classes_, self._encoded_labels = np.unique(y, return_inverse=True)
        return self

    def minkowski_distance(self, A, B):
        delta = np.abs(np.asarray(A, dtype=float) - np.asarray(B, dtype=float))
        if self.p == 1:
            power = delta
        elif self.p == 2:
            power = delta * delta
        elif self.p == 3:
            power = delta * delta * delta
        else:
            power = delta ** self.p
        total = np.sum(power, axis=-1)
        if self.p == 1:
            return total
        if self.p == 2:
            return np.sqrt(total)
        if self.p == 3:
            return np.cbrt(total)
        return total ** (1 / self.p)

    @staticmethod
    def _select_neighbors(d, k):
        """Ambil k jarak terkecil, dengan tie-break indeks training seperti stable argsort."""
        if k == len(d):
            return np.argsort(d, kind='stable')
        candidates = np.argpartition(d, k - 1)[:k]
        cutoff = d[candidates].max()
        # argpartition tidak menjamin urutan pada jarak yang sama.
        # Ambil seluruh kandidat di bawah batas, lalu isi sisanya dengan
        # indeks training terkecil yang tepat sama dengan jarak batas.
        closer = candidates[d[candidates] < cutoff]
        tied = np.flatnonzero(d == cutoff)[:k - len(closer)]
        idx = np.concatenate((closer, tied))
        # Urutkan hanya k tetangga; jarak adalah kunci utama, indeks sekunder.
        return idx[np.lexsort((idx, d[idx]))]

    def kneighbors(self, X, return_distance=False):
        if not hasattr(self, 'X_train'):
            raise ValueError('Model must be fitted first')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1] or not np.isfinite(X).all():
            raise ValueError('Invalid prediction features')
        indices = np.empty((len(X), self.k), dtype=int)
        distances = np.empty((len(X), self.k), dtype=float)
        for i, row in enumerate(X):
            d = self.minkowski_distance(self.X_train, row)
            idx = self._select_neighbors(d, self.k)
            indices[i], distances[i] = idx, d[idx]
        return (distances, indices) if return_distance else indices

    def _nearest_indices(self, X_new):
        return self.kneighbors(np.asarray(X_new).reshape(1, -1))[0]

    def neighbor_labels(self, X):
        return self.y_train[self.kneighbors(X)]

    def _calculate_weights(self, distances, alpha=None):
        """Dapat menerima satu vektor atau matriks jarak (satu baris per query)."""
        d = np.asarray(distances, dtype=float)
        a = self.alpha if alpha is None else alpha
        if not np.isfinite(a) or a < 0 or d.ndim not in (1, 2) or d.shape[-1] == 0 or not np.isfinite(d).all() or np.any(d < 0):
            raise ValueError('Invalid distances or alpha')
        if a == 0:
            return np.ones_like(d)
        exact = d == 0
        # Faktor min(d)^alpha sama untuk satu query; tidak mengubah proporsi suara.
        ratio = np.divide(d.min(axis=-1, keepdims=True), d, out=np.zeros_like(d), where=~exact)
        return np.where(exact.any(axis=-1, keepdims=True), exact.astype(float), ratio ** a)

    def probabilities_from_neighbors(self, distances, indices, alpha=None):
        d, idx = np.asarray(distances), np.asarray(indices)
        if d.ndim != 2 or idx.shape != d.shape:
            raise ValueError('Invalid neighbor arrays')
        weights = self._calculate_weights(d, alpha=alpha)
        labels = self._encoded_labels[idx]
        votes = np.column_stack([np.sum(weights * (labels == c), axis=1) for c in range(len(self.classes_))])
        return votes / votes.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        d, idx = self.kneighbors(X, return_distance=True)
        return self.probabilities_from_neighbors(d, idx)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _predict_one(self, X_new):
        return self.predict(np.asarray(X_new).reshape(1, -1))[0]

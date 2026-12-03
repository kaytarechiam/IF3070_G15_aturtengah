import numpy as np
import pandas as pd

from src.preprocessing.classification import ClassificationPreprocessor

from ..config import MEDIAN_COLUMNS, PIC4_CLEANING_CONFIGS


DOMAIN_SENTINEL_COLUMNS = {"durasi_registrasi_domain", "usia_domain"}


class NaiveBayesBinner:
    def __init__(self, n_bins, *, hyperlink_pair=None):
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if hyperlink_pair not in (None, "domain_dengan_copyright"):
            raise ValueError("Only the copyright flag can be paired with hyperlink count")
        self.n_bins = n_bins
        self.hyperlink_pair = hyperlink_pair

    def fit_transform(self, X):
        self.columns_ = X.columns.tolist()
        self.schemas_ = []
        pair = None
        if self.hyperlink_pair is not None:
            pair = ("jumlah_hyperlink", self.hyperlink_pair)
            if not all(col in self.columns_ for col in pair):
                raise ValueError("Hyperlink pairing requires the hyperlink count and selected flag")
        for col in self.columns_:
            raw = X[col].dropna().to_numpy(dtype=float)
            if not np.isfinite(raw).all():
                raise ValueError(f"Non-finite values in {col}")
            levels = np.unique(raw)
            if len(levels) <= 12 and np.equal(levels, np.floor(levels)).all():
                self.schemas_.append(("discrete", levels, len(levels) + 2))
            else:
                values = raw[raw != 0]
                if col in DOMAIN_SENTINEL_COLUMNS:
                    values = values[values != -1]
                n_bins = self.n_bins
                cuts = np.unique(np.quantile(values, np.arange(1, n_bins) / n_bins)) if len(values) else np.array([])
                if len(values):
                    cuts = cuts[(cuts > values.min()) & (cuts < values.max())]
                self.schemas_.append(("quantile", cuts, len(cuts) + 4))

        self.cardinalities_ = [size for _, _, size in self.schemas_]
        self.pair_indices_ = None
        if pair is not None:
            first, second = (self.columns_.index(col) for col in pair)
            self.pair_indices_ = (first, second)
            self.cardinalities_[first] *= self.cardinalities_[second]
            del self.cardinalities_[second]
        return self.transform(X)

    def transform(self, X):
        if X.columns.tolist() != self.columns_:
            raise ValueError("Categorical feature columns must match training order")
        raw = X.to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError("Categorical features cannot contain infinite values")
        codes = np.zeros(raw.shape, dtype=int)
        for i, (col, (kind, limits, _)) in enumerate(zip(self.columns_, self.schemas_)):
            observed = ~np.isnan(raw[:, i])
            values = raw[observed, i]
            if kind == "discrete":
                positions = np.searchsorted(limits, values)
                known = positions < len(limits)
                known[known] &= limits[positions[known]] == values[known]
                codes[observed, i] = np.where(known, positions + 2, 1)
            else:
                encoded = np.searchsorted(limits, values, side="right") + 3
                encoded[values == 0] = 1
                if col in DOMAIN_SENTINEL_COLUMNS:
                    encoded[values == -1] = 2
                codes[observed, i] = encoded
        if getattr(self, "pair_indices_", None) is not None:
            first, second = self.pair_indices_
            second_size = self.schemas_[second][2]
            codes[:, first] = codes[:, first] * second_size + codes[:, second]
            codes = np.delete(codes, second, axis=1)
        return codes


def _clean_kdb_pair(X_train, X_eval, cleaning):
    if cleaning == "separate_missing":
        return X_train, X_eval
    if cleaning in PIC4_CLEANING_CONFIGS:
        prep = ClassificationPreprocessor(**PIC4_CLEANING_CONFIGS[cleaning])
        return prep.fit_transform(X_train), prep.transform(X_eval)
    if cleaning != "median_with_indicators":
        raise ValueError(f"Unsupported KDB cleaning variant: {cleaning}")

    columns = X_train.columns.intersection(MEDIAN_COLUMNS, sort=False)
    medians = X_train[columns].median()

    def transform(X):
        indicators = X[columns].isna().astype(int).add_suffix("__missing")
        return pd.concat([X.fillna(medians), indicators], axis=1)

    return transform(X_train), transform(X_eval)

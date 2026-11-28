import numpy as np
import pandas as pd


class RegressionPreprocessor:

    def __init__(self):
        self.mean_features = [
            "tinggi_cm",
            "berat_kg"
        ]

        self.median_features = [
            "nilai_pasar",
            "klausul_pelepasan",
            "akselerasi",
            "level_liga"
        ]

        self.group_features = [
            "kiper_posisi",
            "kiper_refleks"
        ]

        self.categorical_features = [
            "posisi_utama",
            "kaki_dominan",
            "tipe_badan"
        ]

        self.group_column = "posisi_utama"

        self.imputation_values = {}
        self.group_medians = {}
        self.global_medians = {}

        self.is_fitted = False

    def fit(self, X, y=None):
        self.is_fitted = False

        self.imputation_values = {}
        self.group_medians = {}
        self.global_medians = {}

        # Mean imputation
        for feature in self.mean_features:
            self.imputation_values[feature] = (
                X[feature].mean()
            )

        # Median imputation
        for feature in self.median_features:
            self.imputation_values[feature] = (
                X[feature].median()
            )

        # Group-based median imputation
        for feature in self.group_features:
            self.group_medians[feature] = (
                X.groupby(self.group_column)[feature]
                .median()
                .to_dict()
            )

            self.global_medians[feature] = (
                X[feature].median()
            )

        self.is_fitted = True

        return self
    
    def _clean(self, X):
        X_processed = X.copy()

        # Mean and median imputation
        X_processed = X_processed.fillna(
            self.imputation_values
        )

        # Group-based median imputation
        for feature in self.group_features:
            group_values = X_processed[
                self.group_column
            ].map(
                self.group_medians[feature]
            )

            X_processed[feature] = (
                X_processed[feature]
                .fillna(group_values)
                .fillna(self.global_medians[feature])
            )

        # Categorical imputation
        for feature in self.categorical_features:
            X_processed[feature] = (
                X_processed[feature].fillna("Unknown")
            )

        return X_processed

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        return self._clean(X)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
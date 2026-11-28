import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

class RegressionPreprocessor:

    def __init__(self, encode=False):
        self.encode = encode

        self.encoder = None
        self.encoded_features = []
        self.numeric_features = []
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

        X_cleaned = self._clean(X)

        self.numeric_features = [
            col for col in X_cleaned.columns
            if col not in self.categorical_features
        ]

        self.encoder = None
        self.encoded_features = []

        if self.encode:
            self.encoder = OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            )

            self.encoder.fit(
                X_cleaned[self.categorical_features]
            )

            self.encoded_features = (
                self.encoder.get_feature_names_out(
                    self.categorical_features
                ).tolist()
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
    
    def _encode(self, X):
        if self.encoder is None:
            return X.copy()

        X_encoded = self.encoder.transform(
            X[self.categorical_features]
        )

        encoded_df = pd.DataFrame(
            X_encoded,
            columns=self.encoded_features,
            index=X.index
        )

        numeric_df = X[
            self.numeric_features
        ].copy()

        return pd.concat(
            [numeric_df, encoded_df],
            axis=1
        )

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        X_processed = self._clean(X)

        X_processed = self._encode(X_processed)

        return X_processed

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
from sklearn.preprocessing import (StandardScaler,RobustScaler)
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

class ClassificationPreprocessor:

    def __init__(
        self,
        sentinel_strategy="keep",
        scaling="none",
        feature_selection=False,
        correlation_threshold=0.9,
        use_pca=False,
        pca_variance=0.95,
        impute=True
    ):
        self.input_features = []
        if sentinel_strategy not in ["keep", "indicator"]:
            raise ValueError("Invalid sentinel strategy")
        
        self.sentinel_strategy = sentinel_strategy

        self.sentinel_features = [
            "durasi_registrasi_domain",
            "usia_domain"
        ]

        self.sentinel_medians = {}

        self.median_features = [
            "jumlah_css_eksternal",
            "jumlah_redirect",
            "jumlah_garis_miring",
            "panjang_url",
            "jumlah_titik",
            "rasio_digit_url",
            "jumlah_hyperlink"
        ]

        self.mode_features = [
            "formulir_login"
        ]

        self.imputation_values = {}
        self.is_fitted = False
        
        if scaling not in ["none", "standard", "robust"]:
            raise ValueError("Invalid scaling strategy")

        self.scaling = scaling
        self.scaler = None

        self.binary_features = []
        self.scaling_features = []

        if not 0 < correlation_threshold <= 1:
            raise ValueError(
                "Correlation threshold must be between 0 and 1"
            )

        self.feature_selection = feature_selection
        self.correlation_threshold = correlation_threshold

        self.dropped_features = []
        self.selected_features = []

        if not 0 < pca_variance < 1:
            raise ValueError(
                "PCA variance must be between 0 and 1"
            )

        if use_pca and scaling == "none":
            raise ValueError(
                "PCA requires feature scaling"
            )

        self.use_pca = use_pca
        self.pca_variance = pca_variance

        self.pca = None
        self.pca_features = []

        self.impute = impute

        if not impute and (
            scaling != "none"
            or use_pca
            or feature_selection
        ):
            raise ValueError(
                "Disabling imputation requires "
                "scaling, PCA, and feature selection "
                "to be disabled."
            )

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if X.empty:
            raise ValueError("Input must not be empty.")

        if X.columns.duplicated().any():
            raise ValueError(
                "Duplicate feature names detected."
            )

        if "id" in X.columns or "target" in X.columns:
            raise ValueError(
                "Input must not contain id or target."
            )

        non_numeric = X.select_dtypes(
            exclude="number"
        ).columns.tolist()

        if non_numeric:
            raise ValueError(
                f"Non-numeric features: {non_numeric}"
            )

        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError(
                "Input contains infinite values."
            )

    def fit(self, X, y=None):
        self.is_fitted = False
        self.imputation_values = {}

        self._validate_input(X)

        self.input_features = X.columns.tolist()

        if y is not None:
            if not isinstance(y, pd.Series):
                raise TypeError(
                    "Target must be a pandas Series."
                )

            if not X.index.equals(y.index):
                raise ValueError(
                    "Feature and target indices must match."
                )

            if y.isna().any():
                raise ValueError(
                    "Target contains missing values."
                )
        self.sentinel_medians = {}

        if self.sentinel_strategy == "indicator":
            for feature in self.sentinel_features:
                valid_values = X.loc[
                    X[feature] != -1, feature
                ].dropna()

                self.sentinel_medians[feature] = (
                    valid_values.median()
                )

        if self.impute:
            for feature in self.median_features:
                self.imputation_values[feature] = (
                    X[feature].median()
                )

            for feature in self.mode_features:
                self.imputation_values[feature] = (
                    X[feature].mode().iloc[0]
                )

        X_cleaned = self._clean(X)

        self.dropped_features = []

        if self.feature_selection:
            if y is None:
                raise ValueError(
                    "Target is required for feature selection"
                )

            self.dropped_features = self._select_features(
                X_cleaned, y
            )

        self.selected_features = [
            col for col in X_cleaned.columns
            if col not in self.dropped_features
        ]

        X_cleaned = X_cleaned[self.selected_features]

        self.binary_features = [
            col for col in X_cleaned.columns
            if set(
                X_cleaned[col].dropna().unique()
            ).issubset({0, 1})
        ]

        self.scaling_features = [
            col for col in X_cleaned.columns
            if col not in self.binary_features
        ]

        self.scaler = None

        if self.scaling == "standard":
            self.scaler = StandardScaler()

        elif self.scaling == "robust":
            self.scaler = RobustScaler()

        if self.scaler is not None:
            self.scaler.fit(
                X_cleaned[self.scaling_features]
            )

        self.pca = None
        self.pca_features = []

        if self.use_pca:
            X_scaled = X_cleaned.copy()

            X_scaled = X_scaled.astype({
                col: "float64"
                for col in self.scaling_features
            })

            X_scaled[self.scaling_features] = (
                self.scaler.transform(
                    X_scaled[self.scaling_features]
                )
            )

            self.pca = PCA(
                n_components=self.pca_variance,
                svd_solver="full"
            )

            self.pca.fit(X_scaled)

            self.pca_features = [
                f"PC{i + 1}"
                for i in range(self.pca.n_components_)
            ]

        self.is_fitted = True

        return self
    
    def _clean(self, X):
        X_processed = X.copy()

        if self.impute:
            X_processed = X_processed.fillna(
                self.imputation_values
            )

        if self.sentinel_strategy == "indicator":
            for feature in self.sentinel_features:
                sentinel_mask = X_processed[feature] == -1

                X_processed[f"{feature}_sentinel"] = (
                    sentinel_mask.astype(int)
                )

                X_processed.loc[
                    sentinel_mask, feature
                ] = self.sentinel_medians[feature]

        return X_processed
    
    def _select_features(self, X, y):
        feature_corr = X.corr().abs()

        target_corr = X.corrwith(y).abs().fillna(0)

        upper_triangle = feature_corr.where(
            np.triu(
                np.ones(feature_corr.shape),
                k=1
            ).astype(bool)
        )

        dropped = set()

        for col in upper_triangle.columns:
            correlated_features = upper_triangle.index[
                upper_triangle[col]
                >= self.correlation_threshold
            ]

            for other in correlated_features:
                if col in dropped or other in dropped:
                    continue

                if target_corr[col] >= target_corr[other]:
                    dropped.add(other)
                else:
                    dropped.add(col)

        return [
            col for col in X.columns
            if col in dropped
        ]

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        self._validate_input(X)

        X = self._align_features(X)

        X_processed = self._clean(X)

        X_processed = X_processed[
            self.selected_features
        ].copy()

        if self.scaler is not None:
            X_processed = X_processed.astype({
                col: "float64"
                for col in self.scaling_features
            })

            X_processed[self.scaling_features] = (
                self.scaler.transform(
                    X_processed[self.scaling_features]
                )
            )

        if self.pca is not None:
            X_processed = pd.DataFrame(
                self.pca.transform(X_processed),
                columns=self.pca_features,
                index=X_processed.index
            )

        return X_processed
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
    
    def _align_features(self, X):
        missing_features = [
            col for col in self.input_features
            if col not in X.columns
        ]

        extra_features = [
            col for col in X.columns
            if col not in self.input_features
        ]

        if missing_features or extra_features:
            raise ValueError(
                f"Missing features: {missing_features}. "
                f"Extra features: {extra_features}."
            )

        return X[self.input_features].copy()
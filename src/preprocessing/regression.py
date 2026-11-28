import numpy as np
import pandas as pd
from sklearn.preprocessing import (OneHotEncoder, StandardScaler)
from sklearn.decomposition import PCA

class RegressionPreprocessor:

    def __init__(
        self,
        encode=False,
        log_transform=False,
        scaling="none",
        feature_selection=False,
        correlation_threshold=0.9,
        use_pca=False,
        pca_variance=0.95
    ):
        self.input_features = []
        if not 0 < pca_variance < 1:
            raise ValueError(
                "Invalid PCA variance threshold."
            )

        if use_pca and not encode:
            raise ValueError(
                "PCA requires categorical encoding."
            )

        if use_pca and scaling == "none":
            raise ValueError(
                "PCA requires feature scaling."
            )

        self.use_pca = use_pca
        self.pca_variance = pca_variance

        self.pca = None
        self.pca_features = []

        if not 0 < correlation_threshold <= 1:
            raise ValueError(
                "Invalid correlation threshold."
            )

        self.feature_selection = feature_selection
        self.correlation_threshold = correlation_threshold

        self.dropped_features = []
        self.selected_features = []

        if scaling not in ["none", "standard"]:
            raise ValueError(
                "Invalid scaling strategy."
            )

        self.scaling = scaling
        self.scaler = None
        self.scaling_features = []
        self.log_transform = log_transform

        self.financial_features = [
            "nilai_pasar",
            "gaji",
            "klausul_pelepasan"
        ]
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

            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Target must be numerical."
                )

            if not np.isfinite(
                y.to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    "Target contains invalid values."
                )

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
        X_cleaned = self._log_transform(X_cleaned)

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

        X_encoded = self._encode(X_cleaned)

        self.dropped_features = []

        if self.feature_selection:
            if y is None:
                raise ValueError(
                    "Target is required for feature selection."
                )

            if not X.index.equals(y.index):
                raise ValueError(
                    "Feature and target indices must match."
                )

            self.dropped_features = self._select_features(
                X_encoded, y
            )

        self.selected_features = [
            col for col in X_encoded.columns
            if col not in self.dropped_features
        ]

        X_encoded = X_encoded[
            self.selected_features
        ].copy()

        self.scaling_features = [
            col for col in self.numeric_features
            if col in self.selected_features
        ]

        self.scaler = None

        if self.scaling == "standard":
            self.scaler = StandardScaler()

            self.scaler.fit(
                X_encoded[self.scaling_features]
            )

        self.pca = None
        self.pca_features = []

        if self.use_pca:
            X_scaled = self._scale(X_encoded)

            self.pca = PCA(
                n_components=self.pca_variance,
                svd_solver="full"
            )

            self.pca.fit(X_scaled)

            self.pca_features = [
                f"PC{i + 1}"
                for i in range(
                    self.pca.n_components_
                )
            ]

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
    
    def _log_transform(self, X):
        X_processed = X.copy()

        if self.log_transform:
            if (
                X_processed[self.financial_features] < 0
            ).any().any():
                raise ValueError(
                    "Financial features must be non-negative."
                )

            X_processed[self.financial_features] = (
                np.log1p(
                    X_processed[self.financial_features]
                )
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
    
    def _scale(self, X):
        X_processed = X.copy()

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

        return X_processed
    
    def _select_features(self, X, y):
        X_numeric = X[self.numeric_features]

        feature_corr = X_numeric.corr().abs()

        target_corr = (
            X_numeric.corrwith(y)
            .abs()
            .fillna(0)
        )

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
            col for col in X_numeric.columns
            if col in dropped
        ]

    def _reduce_dimensions(self, X):
        if self.pca is None:
            return X.copy()

        return pd.DataFrame(
            self.pca.transform(X),
            columns=self.pca_features,
            index=X.index
        )
    
    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if X.empty:
            raise ValueError(
                "Input must not be empty."
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Duplicate feature names detected."
            )

        if "id" in X.columns or "target" in X.columns:
            raise ValueError(
                "Input must not contain id or target."
            )

        required_features = (
            self.mean_features
            + self.median_features
            + self.group_features
            + self.categorical_features
            + self.financial_features
        )

        missing_required = [
            col for col in dict.fromkeys(required_features)
            if col not in X.columns
        ]

        if missing_required:
            raise ValueError(
                f"Missing required features: "
                f"{missing_required}"
            )

        numeric_columns = [
            col for col in X.columns
            if col not in self.categorical_features
        ]

        non_numeric = X[numeric_columns].select_dtypes(
            exclude="number"
        ).columns.tolist()

        if non_numeric:
            raise ValueError(
                f"Non-numeric features: {non_numeric}"
            )

        if np.isinf(
            X[numeric_columns].to_numpy(dtype=float)
        ).any():
            raise ValueError(
                "Input contains infinite values."
            )

        for feature in self.categorical_features:
            valid_values = X[feature].dropna()

            if not valid_values.map(
                lambda value: isinstance(value, str)
            ).all():
                raise ValueError(
                    f"Invalid categorical values "
                    f"in {feature}."
                )
            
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

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        self._validate_input(X)

        X = self._align_features(X)

        X_processed = self._clean(X)

        X_processed = self._log_transform(X_processed)

        X_processed = self._encode(X_processed)

        X_processed = X_processed[
            self.selected_features
        ].copy()

        X_processed = self._scale(X_processed)

        X_processed = self._reduce_dimensions(
            X_processed
        )

        return X_processed

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
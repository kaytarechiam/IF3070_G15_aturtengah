from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler
)

class ClassificationPreprocessor:

    def __init__(
        self,
        sentinel_strategy="keep",
        scaling="none"
    ):  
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

    def fit(self, X):
        self.sentinel_medians = {}

        if self.sentinel_strategy == "indicator":
            for feature in self.sentinel_features:
                valid_values = X.loc[
                    X[feature] != -1, feature
                ].dropna()

                self.sentinel_medians[feature] = (
                    valid_values.median()
                )
        self.is_fitted = False
        self.imputation_values = {}

        for feature in self.median_features:
            self.imputation_values[feature] = (
                X[feature].median()
            )

        for feature in self.mode_features:
            self.imputation_values[feature] = (
                X[feature].mode().iloc[0]
            )
        X_cleaned = self._clean(X)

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
            
        self.is_fitted = True

        return self
    
    def _clean(self, X):
        X_processed = X.copy()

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

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        X_processed = self._clean(X)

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
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
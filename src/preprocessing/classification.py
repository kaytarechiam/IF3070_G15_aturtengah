class ClassificationPreprocessor:

    def __init__(self, sentinel_strategy="keep"):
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

        self.is_fitted = True

        return self
    
    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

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
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
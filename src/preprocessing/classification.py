class ClassificationPreprocessor:

    def __init__(self):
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

        return X_processed
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
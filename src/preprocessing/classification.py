
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class ClassificationPreprocessor:

    def __init__(
        self,
        scaling="none",
        impute=True
    ):
        if scaling not in ["none", "standard"]:
            raise ValueError("Invalid scaling strategy.")

        if not impute and scaling != "none":
            raise ValueError(
                "Disabling imputation requires scaling "
                "to be disabled."
            )

        self.scaling = scaling
        self.impute = impute

        self.sentinel_features = [
            "durasi_registrasi_domain",
            "usia_domain",
            "lalu_lintas_web",
            "peringkat_halaman"
        ]

        self.binary_features = [
            "alamat_ip",
            "token_https",
            "domain_punycode",
            "port_nonstandar",
            "tld_di_path",
            "tld_di_subdomain",
            "subdomain_abnormal",
            "awalan_akhiran",
            "domain_acak",
            "layanan_pemendek",
            "ekstensi_path",
            "domain_di_merek",
            "merek_di_subdomain",
            "merek_di_path",
            "tld_mencurigakan",
            "laporan_statistik",
            "formulir_login",
            "favicon_eksternal",
            "penggunaan_iframe",
            "jendela_popup",
            "event_onmouseover",
            "klik_kanan",
            "judul_kosong",
            "domain_di_judul",
            "domain_dengan_copyright",
            "domain_terdaftar_whois",
            "catatan_dns",
            "indeks_google"
        ]

        self.input_features = []
        self.selected_features = []
        self.mean_features = []
        self.mode_features = []
        self.scaling_features = []
        self.imputation_values = {}
        self.scaler = None
        self.is_fitted = False

    def fit(self, X, y=None):
        self.is_fitted = False
        self._validate_input(X)
        self.input_features = X.columns.tolist()
        self.selected_features = self.input_features.copy()

        if y is not None:
            if not isinstance(y, pd.Series):
                raise TypeError("Target must be a pandas Series.")
            if not X.index.equals(y.index):
                raise ValueError("Feature and target indices must match.")
            if y.isna().any():
                raise ValueError("Target contains missing values.")

        X_cleaned = self._handle_invalid_values(X)
        self.mode_features = [col for col in X_cleaned.columns if col in self.binary_features]
        self.mean_features = [col for col in X_cleaned.columns if col not in self.binary_features]
        self.imputation_values = {}

        if self.impute:
            for feature in self.mean_features:
                value = X_cleaned[feature].mean()

                if pd.isna(value):
                    raise ValueError(
                        f"Cannot impute {feature}: "
                        "all training values are missing."
                    )

                self.imputation_values[feature] = value

            for feature in self.mode_features:
                modes = X_cleaned[feature].mode()

                if modes.empty:
                    raise ValueError(
                        f"Cannot impute {feature}: "
                        "all training values are missing."
                    )

                self.imputation_values[feature] = modes.iloc[0]

        X_cleaned = self._clean(X)
        self.scaling_features = self.mean_features.copy()
        self.scaler = None

        if self.scaling == "standard":
            self.scaler = StandardScaler()
            self.scaler.fit(X_cleaned[self.scaling_features])

        self.is_fitted = True
        return self

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if X.empty:
            raise ValueError("Input must not be empty.")
        if X.columns.duplicated().any():
            raise ValueError("Duplicate feature names detected.")
        if "id" in X.columns or "target" in X.columns:
            raise ValueError("Input must not contain id or target.")

        non_numeric = X.select_dtypes(exclude="number").columns.tolist()

        if non_numeric:
            raise ValueError(f"Non-numeric features: {non_numeric}")

        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError("Input contains infinite values.")

    def _handle_invalid_values(self, X):
        X_processed = X.copy()

        for feature in self.sentinel_features:
            if feature in X_processed.columns:
                X_processed[feature] = (X_processed[feature].replace(-1, np.nan))

        return X_processed

    def _clean(self, X):
        X_processed = self._handle_invalid_values(X)

        if self.impute:
            X_processed = X_processed.fillna(self.imputation_values)

        return X_processed

    def _align_features(self, X):
        missing_features = [col for col in self.input_features if col not in X.columns]
        extra_features = [col for col in X.columns if col not in self.input_features]

        if missing_features or extra_features:
            raise ValueError(
                f"Missing features: {missing_features}. "
                f"Extra features: {extra_features}."
            )

        return X[self.input_features].copy()

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted first.")

        self._validate_input(X)
        X = self._align_features(X)
        X_processed = self._clean(X)

        if self.scaler is not None:
            X_processed = X_processed.astype({col: "float64" for col in self.scaling_features})
            X_processed[self.scaling_features] = self.scaler.transform(X_processed[self.scaling_features])

        return X_processed

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

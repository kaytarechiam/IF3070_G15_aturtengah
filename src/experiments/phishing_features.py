import numpy as np
import pandas as pd


class PhishingFeatures:
    def __init__(self, mode="baseline"):
        self.mode = mode
        self.columns_ = None

    @staticmethod
    def _ratio(numerator, denominator):
        return numerator / denominator.where(denominator > 0)

    # Kelompok fitur URL, konten, dan layanan eksternal: https://arxiv.org/pdf/2010.12847
    # Rumus gabungan berikut adalah hipotesis eksperimen dari fitur yang sudah tersedia.
    def _build(self, data):
        features = data.copy()
        if self.mode == "baseline":
            return features
        lexical = self.mode in ("lexical", "all", "all_missing", "compact", "top40")
        links = self.mode in ("links", "all", "all_missing", "compact", "top40")
        domain = self.mode in ("domain", "all", "all_missing", "compact", "top40")
        if lexical:
            length = data["panjang_url"]
            host = data["panjang_hostname"]
            nonhost = (length - host).clip(lower=0)
            symbols = ["jumlah_titik", "jumlah_tanda_hubung", "jumlah_at", "jumlah_tanda_tanya",
                       "jumlah_dan", "jumlah_sama_dengan", "jumlah_garis_bawah", "jumlah_tilde",
                       "jumlah_persen", "jumlah_garis_miring", "jumlah_bintang", "jumlah_titik_dua",
                       "jumlah_koma", "jumlah_titik_koma", "jumlah_dolar", "jumlah_spasi"]
            symbol_count = data[symbols].sum(axis=1, min_count=len(symbols))
            features["panjang_nonhostname"] = nonhost
            features["rasio_hostname_url"] = self._ratio(host, length)
            features["jumlah_simbol_url"] = symbol_count
            features["kepadatan_simbol_url"] = self._ratio(symbol_count, length)
            features["kepadatan_subdomain"] = self._ratio(data["jumlah_subdomain"], host)
            features["perkiraan_digit_nonhostname"] = (
                data["rasio_digit_url"] * length - data["rasio_digit_host"] * host).clip(lower=0)
            features["kepadatan_digit_nonhostname"] = self._ratio(features["perkiraan_digit_nonhostname"], nonhost)
            features["selisih_kata_terpanjang"] = data["kata_terpanjang_path"] - data["kata_terpanjang_host"]
            features["rasio_kata_path_host"] = self._ratio(data["rata_kata_path"], data["rata_kata_host"])
        if links:
            count = data["jumlah_hyperlink"]
            internal = data["rasio_hyperlink_internal"]
            external = data["rasio_hyperlink_eksternal"]
            features["perkiraan_hyperlink_internal"] = count * internal
            features["perkiraan_hyperlink_eksternal"] = count * external
            residual = (1 - internal - external).clip(lower=0, upper=1)
            features["sisa_proporsi_hyperlink"] = residual.mask(residual < 1e-12, 0)
            features["selisih_proporsi_hyperlink"] = external - internal
            features["interaksi_hyperlink_anchor"] = count * data["anchor_aman"] / 100
            features["selisih_proporsi_media"] = (data["rasio_media_eksternal"] - data["rasio_media_internal"]) / 100
            features["interaksi_link_media_eksternal"] = external * data["rasio_media_eksternal"] / 100
            features["kepadatan_css_eksternal"] = self._ratio(data["jumlah_css_eksternal"], count)
            features["interaksi_login_link_eksternal"] = data["formulir_login"] * external
        if domain:
            age = data["usia_domain"].where(data["usia_domain"] >= 0)
            duration = data["durasi_registrasi_domain"].where(data["durasi_registrasi_domain"] >= 0)
            traffic = np.log1p(data["lalu_lintas_web"].where(data["lalu_lintas_web"] >= 0))
            rank = data["peringkat_halaman"]
            features["rasio_durasi_usia"] = duration / (age + 1)
            features["total_usia_durasi"] = age + duration
            features["interaksi_usia_peringkat"] = np.log1p(age) * rank
            features["interaksi_traffic_peringkat"] = traffic * rank
            features["interaksi_indeks_peringkat"] = data["indeks_google"] * rank
            features["interaksi_indeks_traffic"] = data["indeks_google"] * traffic
            features["jumlah_sentinel_domain"] = data[["usia_domain", "durasi_registrasi_domain"]].eq(-1).sum(axis=1)
        if self.mode == "all_missing":
            for column in data.columns[data.isna().any()]:
                features[column + "_missing"] = data[column].isna().astype(float)
        if self.mode == "compact":
            original = ["panjang_url", "panjang_hostname", "alamat_ip", "jumlah_titik", "jumlah_tanda_hubung",
                        "jumlah_at", "jumlah_subdomain", "tld_di_subdomain", "tld_mencurigakan", "petunjuk_phishing",
                        "domain_di_merek", "merek_di_subdomain", "merek_di_path", "rasio_digit_url", "rasio_digit_host",
                        "kata_terpanjang_host", "kata_terpanjang_path", "rata_kata_host", "rata_kata_path",
                        "jumlah_hyperlink", "rasio_hyperlink_internal", "rasio_hyperlink_eksternal",
                        "jumlah_css_eksternal", "formulir_login", "favicon_eksternal", "domain_di_judul",
                        "domain_terdaftar_whois", "durasi_registrasi_domain", "usia_domain", "lalu_lintas_web",
                        "catatan_dns", "indeks_google", "peringkat_halaman", "rasio_media_internal",
                        "rasio_media_eksternal", "anchor_aman", "tautan_dalam_tag"]
            features = features[original + [column for column in features if column not in data.columns]]
        return features

    # Seleksi dipelajari dari training tiap fold: https://scikit-learn.org/stable/common_pitfalls.html
    def fit(self, data, labels):
        features = self._build(data)
        added = [column for column in features if column not in data.columns]
        self.removed_constant_ = [column for column in added if features[column].nunique(dropna=False) <= 1]
        features = features.drop(columns=self.removed_constant_)
        if self.mode == "top40":
            scores = features.corrwith(labels).abs().fillna(0)
            order = sorted(features.columns, key=lambda column: (-scores[column], column))
            features = features[order[:40]]
        self.columns_ = features.columns.tolist()
        self.input_columns_ = data.columns.tolist()
        return self

    def transform(self, data):
        if self.columns_ is None:
            raise ValueError("Fitur belum di-fit.")
        features = self._build(data)
        for column in self.columns_:
            if column not in features and column.endswith("_missing"):
                features[column] = data[column[:-8]].isna().astype(float)
        return features[self.columns_].copy()

    def fit_transform(self, data, labels):
        return self.fit(data, labels).transform(data)

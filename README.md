# Tugas Besar 2 IF3070 – Dasar Inteligensi Artifisial

## Kelompok 15 — aturtengah

| NIM | Nama |
|---|---|
| 18224003 | Keira Amelie Hanayesha |
| 18224022 | Kayta Rechia Mazaya |
| 18224060 | R. Athalla Ananda Putra |
| 18224071 | Ellaine Juvina |
| 18224119 | Firanti Naulia Fasya |

## Deskripsi Proyek

Tugas besar ini menerapkan pendekatan supervised learning untuk
menyelesaikan dua permasalahan, yaitu klasifikasi situs phishing
dan regresi rating pemain sepak bola.

Algoritma utama diimplementasikan secara from scratch menggunakan
library komputasi numerik. Hasil implementasi dibandingkan dengan
scikit-learn untuk mengevaluasi performa dan konsistensi model.

### Klasifikasi

Memprediksi probabilitas suatu situs terindikasi sebagai phishing
berdasarkan karakteristik URL, domain, konten halaman, dan informasi
eksternal situs.

Algoritma yang digunakan:

- K-Nearest Neighbors (KNN)
- Decision Tree C4.5
- Categorical Naive Bayes

Pengembangan tambahan mencakup Generalized Distance-Weighted KNN,
rule pruning, serta Weighted K-Dependence Bayes (KDB).

Metrik utama: **ROC-AUC**.

### Regresi

Memprediksi rating pemain sepak bola berdasarkan atribut fisik,
kemampuan teknis, posisi bermain, dan karakteristik pemain lainnya.

Algoritma yang digunakan:

- Linear Regression
- Linear Regression dengan regularisasi L1 (Lasso)
- Linear Regression dengan regularisasi L2 (Ridge)

Pengembangan tambahan dilakukan melalui feature engineering
dan eksperimen konfigurasi model.

Metrik utama: **RMSE**.

---

## Notebook Utama

Notebook berikut merupakan entry point untuk menjalankan
pipeline pemodelan dan mengevaluasi hasil pengerjaan tugas besar.

| Persoalan | Notebook |
|---|---|
| Klasifikasi | [Final Classification Notebook](notebooks/notebook_tugas_besar_2_aturtengah.ipynb) |
| Regresi | [Regression Modeling Notebook](notebooks/regression_modeling.ipynb) |

Notebook mencakup eksplorasi data, preprocessing, pelatihan,
evaluasi, perbandingan implementasi, dan pembuatan prediksi.

## Notebook Pendukung

Notebook berikut mendokumentasikan proses eksplorasi,
pengujian, dan pengembangan masing-masing algoritma.

| Notebook | Deskripsi |
|---|---|
| [Classification EDA](notebooks/classification_eda.ipynb) | Eksplorasi dataset klasifikasi |
| [Regression EDA](notebooks/regression_eda.ipynb) | Eksplorasi dataset regresi |
| [Preprocessing Test](notebooks/preprocessing_test.ipynb) | Pengujian shared preprocessing |
| [KNN Experiment](notebooks/knn_experiment.ipynb) | Hyperparameter tuning dan eksperimen KNN |
| [Decision Tree](notebooks/decision_tree.ipynb) | Pengembangan dan evaluasi C4.5 |
| [Decision Tree Kaggle Comparison](notebooks/decision_tree_kaggle_comparison.ipynb) | Eksperimen tambahan Decision Tree |
| [Naive Bayes Experiments](notebooks/naive_bayes_experiments.ipynb) | Pengembangan Categorical Naive Bayes dan Weighted KDB |

---

## Struktur Repository

```text
IF3070_G15_aturtengah/
├── artefacts/            # Artefak model hasil pelatihan
├── data/
│   ├── classification/   # Dataset klasifikasi
│   └── regression/       # Dataset regresi
├── docs/                 # Laporan dan dokumentasi pengembangan
├── notebooks/            # Notebook utama dan eksperimen
├── output/
│   ├── classification/   # Hasil klasifikasi
│   ├── decision_tree/    # Hasil eksperimen Decision Tree
│   ├── knn/              # Hasil eksperimen KNN
│   ├── naive_bayes/      # Hasil eksperimen Naive Bayes
│   └── regression/       # Hasil regresi
├── src/
│   ├── experiments/     # Modul eksperimen tambahan
│   ├── models/          # Implementasi algoritma
│   └── preprocessing/   # Modul persiapan data
├── tests/               # Pengujian implementasi
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Instalasi dan Penggunaan

### 1. Clone repository

```bash
git clone https://github.com/kaytarechiam/IF3070_G15_aturtengah.git
cd IF3070_G15_aturtengah
```

### 2. Buat virtual environment

```bash
python -m venv .venv
```

Aktivasi virtual environment:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Instal dependensi

```bash
python -m pip install -r requirements.txt
```

Apabila Jupyter belum tersedia:

```bash
python -m pip install notebook ipykernel
```

### 4. Jalankan notebook

Buka repository menggunakan Visual Studio Code atau
jalankan Jupyter Notebook melalui terminal.

```bash
jupyter notebook
```

Pilih notebook utama klasifikasi atau regresi pada folder
`notebooks/`. Pastikan kernel menggunakan virtual environment
yang telah disiapkan.

Jalankan seluruh cell secara berurutan menggunakan
**Restart Kernel & Run All**.

Proses pelatihan dan eksperimen dapat membutuhkan waktu
yang berbeda bergantung pada konfigurasi perangkat.

---

## Data Preprocessing

Preprocessing diimplementasikan sebagai modul bersama pada
folder `src/preprocessing/`.

Konfigurasi preprocessing disesuaikan dengan kebutuhan
masing-masing algoritma, dengan tetap menjaga konsistensi
data training dan validation.

### Klasifikasi

- Konversi sentinel value menjadi missing value pada fitur terkait.
- Mean imputation untuk fitur numerik nonbiner.
- Mode imputation untuk fitur biner.
- Standardization untuk algoritma yang menggunakan jarak.
- Native missing value handling pada Decision Tree C4.5.
- Diskretisasi melalui quantile binning pada Categorical Naive Bayes.

### Regresi

- Penanganan missing value berdasarkan karakteristik fitur.
- One-hot encoding untuk fitur kategorikal.
- Log transformation untuk fitur finansial.
- Standardization fitur numerik.
- Feature engineering tambahan sesuai konfigurasi eksperimen.

Statistik preprocessing dipelajari dari data training
dan diterapkan kembali pada data validation dan testing
untuk mencegah data leakage.

Dokumentasi lengkap tersedia pada
[PREPROCESSING.md](docs/PREPROCESSING.md).

---

## Hasil dan Evaluasi

Evaluasi dilakukan menggunakan metrik yang disesuaikan
dengan masing-masing persoalan.

| Klasifikasi | Regresi |
|---|---|
| ROC-AUC | RMSE |
| Accuracy | MAE |
| Precision | R² |
| Recall | |
| F1-score | |

Hasil evaluasi, hyperparameter terpilih, visualisasi,
dan analisis kesalahan dapat dilihat pada notebook utama
serta folder `output/`.

## Kaggle Submission

File submission dihasilkan melalui proses pelatihan ulang
menggunakan seluruh data berlabel dengan konfigurasi model
yang telah ditentukan.

- Hasil submission klasifikasi tersedia pada folder
  `output/` terkait masing-masing model.
- Hasil submission regresi tersedia pada
  `output/regression/`.

Format submission mengikuti `sample_submission.csv`
dari masing-masing dataset kompetisi.

---

## Dokumentasi

- [Dokumentasi Preprocessing](docs/PREPROCESSING.md)
- [Regression Improvement Log](docs/regression_improvement_log.md)
- [Laporan Tugas Besar](docs/IF3070_G15_aturtengah.pdf)

## Reproducibility

Untuk mereproduksi hasil pengerjaan:

1. Gunakan dataset yang tersedia pada repository.
2. Instal dependensi sesuai `requirements.txt`.
3. Jalankan notebook utama secara berurutan.
4. Gunakan random seed dan konfigurasi eksperimen yang tersedia.
5. Periksa hasil evaluasi dan file output yang dihasilkan.

Notebook eksperimen individual disertakan untuk
mendokumentasikan proses pengembangan dan pemilihan
konfigurasi model.

---

Tugas Besar 2 — IF3070 Dasar Inteligensi Artifisial

Semester I Tahun Akademik 2026/2027

Institut Teknologi Bandung
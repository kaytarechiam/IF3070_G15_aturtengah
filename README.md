## Data Preprocessing

The repository provides configurable preprocessing pipelines for classification and regression tasks.

### Quick Start

```python
from src.preprocessing import prepare_data

data = prepare_data(
    task="classification",
    preprocessing_config={
        "scaling": "standard"
    }
)

X_train = data["X_train"].to_numpy()
y_train = data["y_train"].to_numpy()

X_val = data["X_val"].to_numpy()
y_val = data["y_val"].to_numpy()

X_test = data["X_test"].to_numpy()
```

The development pipeline uses an 80:20 training-validation split with a default random state of 42.

For final Kaggle submissions, use `prepare_submission_data()` to fit preprocessing on the complete labeled dataset.

See [Preprocessing Documentation](docs/PREPROCESSING.md) for supported configurations, model-specific recommendations, API references, and development conventions.

## Naive Bayes

- **Baseline wajib:** jalankan [notebook utama](notebooks/notebook_tugas_besar_2_aturtengah.ipynb#7) untuk membandingkan Categorical Naive Bayes berbasis NumPy dengan scikit-learn. Kedua model menerima hasil *quantile binning* dari pipeline yang sama.
- **Bonus optimisasi:** jalankan [notebook eksperimen Naive Bayes](notebooks/naive_bayes_experiments.ipynb#7) untuk mereproduksi evaluasi lokal weighted KDB.

Kode eksperimen berada di [`src/experiments/naive_bayes/`](src/experiments/naive_bayes/).
`run_naive_bayes.py` mengevaluasi varian Categorical Naive Bayes dengan fitur gabungan,
`run_kdb.py` menjalankan evaluasi KDB, dan `run_tuning.py` menjalankan penalaan.

`Run All` di notebook utama menyimpan pipeline Categorical Naive Bayes dan membuat CSV submisi weighted KDB dari konfigurasi yang sama dengan [CSV submisi sebelumnya](output/naive_bayes/final/submission_kdb_weighted.csv).
Untuk membuat CSV saja, jalankan `python -m src.experiments.naive_bayes.export_kdb`.
Notebook dan perintah tersebut hanya menulis file lokal dan tidak mengunggahnya secara otomatis.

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

- **Baseline wajib:** jalankan `python -m src.evaluation.naive_bayes` untuk membandingkan Gaussian Naive Bayes NumPy dengan scikit-learn.
- **Bonus optimisasi:** jalankan [notebook Naive Bayes](notebooks/naive_bayes_experiments.ipynb#7) untuk mereproduksi evaluasi lokal KDB berbobot.

Kode bonus berada di [`src/experiments/naive_bayes/`](src/experiments/naive_bayes/).
`run_naive_bayes.py` mengevaluasi pembanding kategorikal, `run_kdb.py` menjalankan
evaluasi KDB, dan `run_tuning.py` menjalankan penalaan. Model, preprocessing
khusus, dan pipeline per fold ada di `utils/`. Kode preprocessing bersama PIC 4
tetap di `src/preprocessing/`.

`Run All` di notebook membuat ulang [CSV submisi KDB berbobot](output/naive_bayes/final/submission_kdb_weighted.csv)
secara bawaan. Untuk membuat CSV saja, jalankan `python -m src.experiments.naive_bayes.export_kdb`.
Kedua cara hanya menulis file lokal; tidak ada unggahan otomatis.

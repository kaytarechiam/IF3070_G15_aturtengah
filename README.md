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
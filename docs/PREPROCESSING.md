# Preprocessing Documentation

## 1. Overview

The preprocessing module provides reusable and configurable data preparation pipelines for classification and regression tasks. It ensures consistent data splitting, feature transformation, and evaluation across different model implementations.

All fitted preprocessing parameters are learned exclusively from the training partition during development. Validation and test datasets are transformed using the same fitted parameters.

## 2. Dataset Summary

| Attribute | Classification | Regression |
|---|---:|---:|
| Labeled observations | 8,021 | 12,883 |
| Kaggle test observations | 3,409 | 5,522 |
| Original features | 81 | 48 |
| Numerical features | 81 | 45 |
| Categorical features | 0 | 3 |
| Features after baseline encoding | 81 | 68 |
| Development training observations | 6,416 | 10,306 |
| Validation observations | 1,605 | 2,577 |

The ID and target columns are excluded from the model input features.

## 3. Module Structure

| File | Responsibility |
|---|---|
| `splitting.py` | Reproducible training-validation splitting |
| `classification.py` | Classification-specific preprocessing |
| `regression.py` | Regression-specific preprocessing |
| `pipeline.py` | Integrated development and submission pipelines |

Supporting notebooks:

- `classification_eda.ipynb`: Classification exploratory data analysis.
- `regression_eda.ipynb`: Regression exploratory data analysis.
- `preprocessing_test.ipynb`: Preprocessing implementation verification.

## 4. Classification Preprocessing

### 4.1 Missing Value Handling

Median imputation is applied to the following numerical features:

- `jumlah_css_eksternal`
- `jumlah_redirect`
- `jumlah_garis_miring`
- `panjang_url`
- `jumlah_titik`
- `rasio_digit_url`
- `jumlah_hyperlink`

Mode imputation is applied to `formulir_login`.

Imputation can be disabled for models that implement their own missing value handling mechanisms.

### 4.2 Sentinel Value Handling

Potential sentinel values of -1 were identified in `durasi_registrasi_domain` and `usia_domain`.

Two strategies are supported:

- `keep`: Preserve the original values.
- `indicator`: Replace sentinel values with the median of valid training values and introduce binary indicator features.

The default strategy preserves sentinel values because their exact semantic meaning has not been confirmed.

### 4.3 Feature Scaling

The following scaling strategies are available:

- `none`: No feature scaling.
- `standard`: StandardScaler.
- `robust`: RobustScaler.

Binary features are excluded from scaling to preserve their original representation.

### 4.4 Feature Selection

Optional correlation-based feature selection removes highly correlated features using an absolute Pearson correlation threshold.

When two features exceed or meet the specified threshold, the feature with the higher absolute target correlation is preferred, subject to the greedy selection procedure.

The default correlation threshold is 0.9.

### 4.5 Principal Component Analysis

Optional PCA reduces feature dimensionality while retaining a specified proportion of input variance.

The default explained variance threshold is 95%. PCA requires feature scaling and missing value imputation to be enabled.

### 4.6 Verified Configurations

| Configuration | Output features |
|---|---:|
| Baseline | 81 |
| Sentinel Indicator | 83 |
| StandardScaler | 81 |
| RobustScaler + Indicator | 83 |
| Feature Selection | 80 |
| PCA | 42 |
| Native Missing | 81 |

Feature selection and PCA dimensions are based on the current development training partition.

## 5. Regression Preprocessing

### 5.1 Numerical Imputation

Mean imputation:

- `tinggi_cm`
- `berat_kg`

Median imputation:

- `nilai_pasar`
- `klausul_pelepasan`
- `akselerasi`
- `level_liga`

### 5.2 Position-Based Imputation

The goalkeeper attributes `kiper_posisi` and `kiper_refleks` are imputed using the median associated with each player's primary position.

If the corresponding position is unavailable or has no valid fitted median, the global training median is used as a fallback.

This approach accounts for the substantial differences between goalkeeper and outfield player attributes.

### 5.3 Categorical Imputation and Encoding

Missing categorical values are replaced with `Unknown`.

One-hot encoding is applied to:

- `posisi_utama`
- `kaki_dominan`
- `tipe_badan`

The encoder uses `drop="first"` and `handle_unknown="ignore"`.

The current development dataset produces 23 encoded features, resulting in a total of 68 numerical features.

### 5.4 Financial Log Transformation

Optional `log1p` transformation is applied to:

- `nilai_pasar`
- `gaji`
- `klausul_pelepasan`

The transformation reduces positive skewness and improves the observed linear relationship between these features and the target.

Original zero values are preserved because their invalidity has not been established.

### 5.5 Feature Scaling

StandardScaler is optionally applied to the original numerical features.

One-hot encoded features retain their binary representation.

### 5.6 Feature Selection

Correlation-based feature selection is optionally applied to numerical features only.

All encoded categorical features are retained.

The current development results are:

| Configuration | Retained features |
|---|---:|
| Without log transformation | 55 |
| With log transformation | 56 |

The difference occurs because the correlation between market value and release clause decreases below the selection threshold after imputation and log transformation.

### 5.7 Principal Component Analysis

Optional PCA is applied after categorical encoding and numerical feature scaling.

| Configuration | Input features | Components | Explained variance |
|---|---:|---:|---:|
| PCA Baseline | 68 | 26 | 95.1042% |
| Log + PCA | 68 | 26 | 95.0258% |
| Log + Selection + PCA | 56 | 26 | 95.0565% |

Explained variance is relative to the input representation of each configuration.

### 5.8 Verified Configurations

| Configuration | Output features |
|---|---:|
| Imputation Only | 48 |
| Encoded | 68 |
| Log + Encoding | 68 |
| Standard | 68 |
| Log + Standard | 68 |
| Feature Selection | 55 |
| Log + Feature Selection | 56 |
| PCA | 26 |
| Log + PCA | 26 |
| Log + Selection + PCA | 26 |

## 6. Development Pipeline API

### prepare_data()

```python
from src.preprocessing.pipeline import prepare_data

data = prepare_data(
    task="classification",
    preprocessing_config={},
    validation_size=0.2,
    random_state=42
)
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| task | Required | Classification or regression |
| preprocessing_config | None | Preprocessor keyword arguments |
| validation_size | 0.2 | Validation proportion |
| random_state | 42 | Data splitting seed |

Classification uses stratified splitting. Regression uses random splitting.

### Return Values

| Key | Type | Description |
|---|---|---|
| X_train | DataFrame | Processed training features |
| X_val | DataFrame | Processed validation features |
| X_test | DataFrame | Processed Kaggle test features |
| y_train | Series | Training targets |
| y_val | Series | Validation targets |
| test_ids | Series | Original Kaggle test IDs |
| preprocessor | Object | Fitted preprocessor |
| feature_names | List | Ordered output feature names |

## 7. Configuration Reference

### Classification

| Parameter | Default | Supported values |
|---|---|---|
| sentinel_strategy | keep | keep, indicator |
| scaling | none | none, standard, robust |
| feature_selection | False | True, False |
| correlation_threshold | 0.9 | Greater than 0, up to 1 |
| use_pca | False | True, False |
| pca_variance | 0.95 | Between 0 and 1, exclusive |
| impute | True | True, False |

Disabling imputation requires scaling, feature selection, and PCA to be disabled.

### Regression

| Parameter | Default | Supported values |
|---|---|---|
| encode | False | True, False |
| log_transform | False | True, False |
| scaling | none | none, standard |
| feature_selection | False | True, False |
| correlation_threshold | 0.9 | Greater than 0, up to 1 |
| use_pca | False | True, False |
| pca_variance | 0.95 | Between 0 and 1, exclusive |

Categorical encoding defaults to True when using the integrated pipeline, unless explicitly overridden.

PCA requires encoding and scaling to be enabled.

## 8. Model Development Usage

### K-Nearest Neighbors

```python
data = prepare_data(
    task="classification",
    preprocessing_config={
        "scaling": "standard"
    }
)
```

Recommended experiments include alternative scaling, sentinel indicators, feature selection, and PCA.

### Decision Tree Learning

```python
data = prepare_data(
    task="classification",
    preprocessing_config={
        "scaling": "none",
        "impute": True
    }
)
```

Native missing value handling can be evaluated using:

```python
data = prepare_data(
    task="classification",
    preprocessing_config={
        "impute": False
    }
)
```

The model implementation must explicitly support missing values when imputation is disabled.

### Linear Regression

```python
data = prepare_data(
    task="regression",
    preprocessing_config={
        "encode": True,
        "scaling": "standard"
    }
)
```

### L1 and L2 Regularized Regression

```python
data = prepare_data(
    task="regression",
    preprocessing_config={
        "encode": True,
        "log_transform": True,
        "scaling": "standard"
    }
)
```

The configurations above are recommended starting points. Their predictive performance must be evaluated experimentally.

### Converting Data to NumPy

```python
X_train = data["X_train"].to_numpy()
y_train = data["y_train"].to_numpy()

X_val = data["X_val"].to_numpy()
y_val = data["y_val"].to_numpy()

X_test = data["X_test"].to_numpy()
```

Models must use the actual number of processed features instead of hardcoding input dimensions.

## 9. Final Submission Pipeline

Once the best model configuration and hyperparameters have been determined, use the complete labeled dataset for final model training.

```python
from src.preprocessing.pipeline import (
    prepare_submission_data
)

data = prepare_submission_data(
    task="classification",
    preprocessing_config={
        "scaling": "standard"
    }
)

X_train = data["X_train"].to_numpy()
y_train = data["y_train"].to_numpy()

X_test = data["X_test"].to_numpy()

test_ids = data["test_ids"]
```

The submission pipeline does not create a validation partition.

Both the preprocessor and the selected model must be fitted again using the complete labeled dataset.

The final submission must follow the column names, row ordering, and prediction format required by the corresponding `sample_submission.csv`.

## 10. Development Contract

All model developers should follow these conventions:

- Use the same training-validation split for comparable experiments.
- Do not use the ID column as an input feature.
- Do not include the target column in the input feature matrix.
- Fit preprocessing exclusively on training observations.
- Do not refit preprocessing on validation or test data.
- Preserve the original order of Kaggle test observations.
- Record the preprocessing configuration and model hyperparameters for each experiment.
- Derive model input dimensions dynamically.
- Use the final submission pipeline only after model selection.

## 11. Limitations and Considerations

- Correlation-based feature selection is greedy and does not guarantee optimal predictive performance.
- Pairwise correlation does not capture every form of multicollinearity.
- PCA explained variance is not equivalent to predictive accuracy.
- Unseen categorical values may share the same encoded representation as the reference category.
- Numerical features are scaled, while binary and one-hot encoded features are preserved.
- Feature counts may change when preprocessing is fitted using the complete labeled dataset.
- Cross-validation requires preprocessing to be fitted independently inside each training fold.
- The initial exploratory analysis used the complete labeled dataset. Although preprocessing parameters are subsequently fitted exclusively on training data, the validation partition is not entirely independent of the exploratory design decisions.

## 12. Verification

Preprocessing verification covers:

- Missing value handling.
- Sentinel value handling.
- Position-based imputation.
- Categorical encoding.
- Financial log transformation.
- Feature scaling.
- Feature selection.
- Principal component analysis.
- Input validation.
- Feature order alignment.
- Row index preservation.
- Training, validation, and test schema consistency.
- Fitted state preservation.
- Integrated development pipeline.
- Full training submission pipeline.

See `notebooks/preprocessing_test.ipynb` for implementation details and verification results.
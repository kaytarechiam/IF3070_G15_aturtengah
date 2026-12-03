# Preprocessing Documentation

IF3070 Dasar Inteligensi Artifisial — Tugas Besar 2 | G15 aturtengah

## 1. Overview

The shared preprocessing module provides a reusable pipeline for phishing classification and football player rating regression. Its design follows Materi 08, the assignment specification v1.2, Kaggle data dictionaries, exploratory data analysis (EDA), and diagnostic experiments. The module centralizes the preprocessing steps used by both tasks, while model-specific feature engineering is handled separately.

During model development, preprocessing statistics are fitted using only the training partition and then applied consistently to the validation and Kaggle test sets. For the final submission, a new preprocessor is fitted on all labeled observations and applied to the separate Kaggle test set. The training and test datasets are kept separate throughout the fitting process.

## 2. Dataset summary

| Attribute | Classification | Regression |
|---|---:|---:|
| Labeled observations | 8,021 | 12,883 |
| Kaggle test observations | 3,409 | 5,522 |
| Original input features | 81 | 48 |
| Numerical features | 81 | 45 |
| Categorical features | 0 | 3 |
| Expected encoded input features (development split) | 81 | 68 |
| Development training rows | 6,416 | 10,306 |
| Validation rows | 1,605 | 2,577 |

The `id` and `target` columns are excluded from the model input. Test IDs are stored separately and retained for submission generation. The number of features after categorical encoding depends on the category vocabulary learned during fitting. Model implementations should therefore use `feature_names` instead of relying on hardcoded feature dimensions.

## 3. Module structure

| File | Responsibility |
|---|---|
| `src/preprocessing/splitting.py` | Reproducible training-validation splitting |
| `src/preprocessing/classification.py` | Sentinel conversion, mean/mode imputation, optional standardization |
| `src/preprocessing/regression.py` | Feature-specific imputation, financial log transformation, encoding, standardization |
| `src/preprocessing/pipeline.py` | Development and submission pipelines |
| `src/preprocessing/__init__.py` | Public API exports |
| `notebooks/preprocessing_test.ipynb` | Implementation and integration checks |

The supporting EDA and experimental notebooks are `classification_eda.ipynb`, `regression_eda.ipynb`, `sentinel_value_experiment.ipynb`, `classification_preprocessing_experiment.ipynb`, and `regression_preprocessing_experiment.ipynb`. These notebooks document the data characteristics and experiments that inform the preprocessing design. Model-specific feature engineering is maintained separately from the shared baseline.

## 4. Classification preprocessing

### 4.1 Invalid values and sentinel conversion

According to the Kaggle classification data dictionary, `-1` represents unavailable information in the following features: `durasi_registrasi_domain`, `usia_domain`, `lalu_lintas_web`, and `peringkat_halaman`. These values are converted to `NaN` before imputation statistics are calculated. The conversion is applied only to the four documented features, rather than globally to all attributes.

The inspected CSV files contain sentinel values in `usia_domain` (1,211 training observations and 570 test observations) and `durasi_registrasi_domain` (31 training observations and 15 test observations). No sentinel values were found in the other two documented features. The conversion rule nevertheless covers all four features, in accordance with the invalid-data treatment described in Materi 08, slides 49 and 76.

### 4.2 Missing value imputation

The classification preprocessing pipeline applies the following imputation strategies:

- **Nonbinary numerical features:** missing values are replaced with the training-set mean, calculated after sentinel conversion.
- **Semantically binary features:** missing values are replaced with the training-set mode. The binary feature list is defined explicitly in the class rather than inferred solely from the observed unique values.
- **Imputation disabled (`impute=False`):** missing values, including converted sentinel values, are preserved for algorithms that support native missing-value handling, such as the implemented C4.5 model.

Mean/mode imputation is used in the shared pipeline based on the diagnostic comparison described in Materi 08, slide 73. The experiments compare mean and median imputation after sentinel conversion; a separate sentinel-value experiment also examines median imputation. The chosen strategy should be evaluated together with the from-scratch model implementations before submission. Imputation does not generate additional missing-value indicator columns.

### 4.3 Scaling

The `scaling` parameter controls feature scaling:

- `none` keeps the imputed feature values on their original scale.
- `standard` applies `StandardScaler` to nonbinary features only. Binary features retain their original representation.

KNN uses standardization. Categorical Naive Bayes applies its own quantile binning to the unscaled, imputed inputs, and Decision Tree also uses unscaled inputs. In this shared implementation, scaling must be disabled when imputation is disabled.

### 4.4 Feature selection and other treatments

All 81 classification features are retained in the shared preprocessing pipeline. Correlation-based feature removal was evaluated separately and did not produce consistent improvements. Outliers are also retained because their invalidity has not been established. EDA found no exact duplicate observations after excluding the ID column, so the pipeline does not perform automatic row deletion.

Class resampling, `RobustScaler`, PCA, and missing-value indicator columns are not included in the shared pipeline. These choices define the baseline preprocessing approach; other treatments may still be considered when justified by a particular model or evaluation result.

## 5. Regression preprocessing

### 5.1 Numerical and group-based imputation

The regression pipeline applies feature-specific imputation strategies:

| Treatment | Features |
|---|---|
| Training mean | `tinggi_cm`, `berat_kg` |
| Training median | `nilai_pasar`, `klausul_pelepasan`, `akselerasi`, `level_liga` |
| Position-based training median | `kiper_posisi`, `kiper_refleks` |

For goalkeeper attributes, missing values are imputed using the fitted median of the player's `posisi_utama` group. If the position is missing or unseen, or the corresponding group has no valid median, the global median calculated from the training data is used. This group-based strategy follows the EDA findings and applies median imputation as described in Materi 08, slide 73. It is an EDA-informed treatment rather than a claim that the method is optimal in every setting.

### 5.2 Categorical imputation and encoding

Missing values in `posisi_utama`, `kaki_dominan`, and `tipe_badan` are replaced with `Unknown`. The categorical features are then processed using one-hot encoding with the following settings:

- `drop="first"`
- `handle_unknown="ignore"`
- Category vocabulary fitted using training data only

A category that does not appear during fitting is represented by an all-zero encoded block. For a feature with two categories, drop-first encoding produces one indicator column when no additional category is present. In the development dataset, the expected output consists of 23 encoded categorical columns and 45 numerical columns, resulting in 68 features in total.

### 5.3 Financial log transformation

After imputation, `log1p(x)` is applied to `nilai_pasar`, `gaji`, and `klausul_pelepasan`. Genuine zero values are preserved because `log1p(0) = 0`; the available documentation does not establish that a zero value represents missing information. Negative financial values are rejected during log-transform validation. The `level_liga` feature remains numerical and is not rounded.

The financial log transformation is enabled by default. In the diagnostic experiment, it reduced the average RMSE by approximately 18.09%. This transformation is an external technique; the relevant source citation should be retained in the program and report: Kuhn & Johnson (2013), DOI as referenced in the project materials.

### 5.4 Standardization and feature retention

`StandardScaler` is applied to the original numerical features after log transformation and categorical encoding. One-hot encoded columns remain binary. Numerical standardization is required for the final Linear Regression training process under the assignment specification, page 13.

All encoded features are retained. In the diagnostic experiment, correlation-based feature removal increased RMSE, so it is not included in the shared pipeline. PCA is not used. Prediction-based financial imputation is also excluded because its observed improvement was small relative to the additional complexity. Outliers and financial zero values remain in the data as baseline decisions; these treatments are not asserted to be universally optimal.

## 6. Experimental evidence

The following results are averages across three diagnostic scikit-learn models evaluated on one development validation split. The values are taken from the supplied experiment result CSV files. They represent diagnostic comparisons, not Kaggle scores or results from the from-scratch model implementations.

| Classification treatment | Mean ROC-AUC | Pipeline treatment |
|---|---:|---|
| Median + mode | 0.891671 | Comparison baseline |
| Mean + mode | 0.894850 | Used in the shared pipeline |
| Median + mode + missing indicators | 0.892148 | Not included |
| Drop `kata_terpanjang_mentah` | 0.889106 | Not included |
| Drop `kata_terpanjang_path` | 0.887874 | Not included |

| Regression treatment | Mean RMSE | Pipeline treatment |
|---|---:|---|
| Baseline | 1.690451 | Comparison baseline |
| Prediction-based financial imputation | 1.684224 | Not included (approximately 0.37% reduction) |
| Financial log transformation | 1.384690 | Used in the shared pipeline (approximately 18.09% reduction) |
| Correlation-based feature removal | 1.793204 | Not included |

The treatment comparisons change one factor at a time, following the approach described in Materi 08, slide 91. Small differences between results do not establish statistical significance. The experiments also do not establish that the combined preprocessing configuration is globally optimal. The supplied results do not include the optional outlier, financial-zero, and position-imputation experiments. The combined configuration should therefore be evaluated with the actual model implementations. Feature selection is documented as an evaluated preprocessing consideration and is not implemented as an additional transformation in the shared pipeline.

## 7. Configuration reference

### ClassificationPreprocessor

| Parameter | Default | Supported values |
|---|---|---|
| `scaling` | `"none"` | `"none"`, `"standard"` |
| `impute` | `True` | `True`, `False` |

### RegressionPreprocessor

| Parameter | Default | Supported values |
|---|---|---|
| `encode` | `True` | `True`, `False` |
| `log_transform` | `True` | `True`, `False` |
| `scaling` | `"standard"` | `"none"`, `"standard"` |

The regression options can be disabled for data inspection or controlled experiments. The final regression configuration for the assignment uses categorical encoding, financial log transformation, and standardization. In the integrated pipeline, `encode` also defaults to `True` when no value is specified.

## 8. Development and submission API

The following example shows how to prepare the classification dataset for model development:

```python
from src.preprocessing import prepare_data, prepare_submission_data

config = {"scaling": "standard", "impute": True}
data = prepare_data(
    task="classification",
    preprocessing_config=config,
    validation_size=0.2,
    random_state=42,
)
```

Classification data is split using stratified sampling, while regression data uses random splitting. The `prepare_data()` function returns the following values:

| Key | Description |
|---|---|
| `X_train`, `X_val`, `X_test` | Processed feature DataFrames |
| `y_train`, `y_val` | Target Series aligned with feature rows |
| `test_ids` | Original Kaggle test IDs |
| `preprocessor` | Fitted preprocessor instance |
| `feature_names` | Ordered processed feature names |

The processed DataFrames can be converted to NumPy arrays when required by a model implementation:

```python
X_train = data["X_train"].to_numpy()
y_train = data["y_train"].to_numpy()
X_val = data["X_val"].to_numpy()
y_val = data["y_val"].to_numpy()

submission = prepare_submission_data(
    task="classification", preprocessing_config=config
)

# Train a fresh final model using submission["X_train"] and submission["y_train"].
# Predict on submission["X_test"] in its original order; use submission["test_ids"].
```

The `prepare_submission_data()` function returns the same keys as `prepare_data()`, except for `X_val` and `y_val`. For submission preparation, the preprocessor is fitted using the complete labeled training dataset and then applied to the separate Kaggle test dataset. The fitted preprocessor should be saved alongside the final model when reproducible inference is required.

## 9. Model-specific configuration and implementation notes

The shared preprocessing configuration for each model is listed below:

| Model | `preprocessing_config` |
|---|---|
| KNN | `{"scaling": "standard", "impute": True}` |
| Categorical Naive Bayes | `{"scaling": "none", "impute": True}` followed by model-specific quantile binning |
| C4.5 from scratch | `{"scaling": "none", "impute": False}` |
| Scikit-learn Decision Tree comparator | `{"scaling": "none", "impute": True}` |
| Linear Regression, L1, L2 and sklearn comparators | `{"encode": True, "log_transform": True, "scaling": "standard"}` |

The shared preprocessing interface uses the parameters listed in Section 7. Model implementations and notebooks should use these supported parameters and avoid relying on preprocessing options that are not part of the shared module, including `sentinel_strategy`, `feature_selection`, `correlation_threshold`, `use_pca`, `pca_variance`, and `scaling="robust"`. PCA- and feature-removal-related fitted attributes are not provided by the shared pipeline. Standalone experiments can remain in their respective notebooks for reference.

The following implementation checks help keep the model notebooks aligned with the shared preprocessing module:

- **Decision Tree PIC:** In `notebooks/decision_tree.ipynb`, call the shared preprocessor without `sentinel_strategy`. Check native missing-value handling using the converted sentinel values. For a fair comparison between the from-scratch and library implementations, also evaluate both models on identical inputs where applicable, separately from tests of native missing-value handling.
- **Naive Bayes PIC:** Check `src/evaluation/naive_bayes.py`. Use imputed data and ensure that the selected Naive Bayes variant supports the resulting feature representation.
- **KNN PIC:** Use imputation and standardization, and ensure that the configuration is consistent in the current notebook or evaluation module.
- **Regression PIC:** In `notebooks/regression_modeling.ipynb`, use the shared preprocessing parameters and remove references to outputs that are not provided by the pipeline, such as `preview.dropped_features` and `preview.pca`. Keep `regression_features.py` and model-specific experiments separate. Apply the financial log transformation only once.

All PICs should use the same preprocessing interface, rerun training and validation after integration, review tuned parameters, and regenerate submissions when necessary. The assignment also requires model save/load functionality and reproducible Kaggle submissions; successful preprocessing tests alone do not verify these requirements.

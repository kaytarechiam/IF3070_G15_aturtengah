from pathlib import Path

import pandas as pd

from .splitting import split_dataset
from .classification import ClassificationPreprocessor
from .regression import RegressionPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data"

def prepare_data(
    task,
    preprocessing_config=None,
    validation_size=0.2,
    random_state=42
):
    if task not in ["classification", "regression"]:
        raise ValueError(
            "Task must be classification or regression."
        )

    if preprocessing_config is None:
        preprocessing_config = {}

    preprocessing_config = preprocessing_config.copy()

    # Load datasets
    data_directory = DATA_ROOT / task

    train_df = pd.read_csv(
        data_directory / "train.csv"
    )

    test_df = pd.read_csv(
        data_directory / "test.csv"
    )

    # Split labeled dataset
    X_train, X_val, y_train, y_val = split_dataset(
        train_df,
        task=task,
        validation_size=validation_size,
        random_state=random_state
    )

    # Separate Kaggle test IDs
    test_ids = test_df["id"].copy()

    X_test = test_df.drop(columns=["id"])

    # Initialize preprocessor
    if task == "classification":
        preprocessor = ClassificationPreprocessor(
            **preprocessing_config
        )

    else:
        preprocessing_config.setdefault(
            "encode", True
        )

        preprocessor = RegressionPreprocessor(
            **preprocessing_config
        )

    # Fit exclusively on training split
    X_train = preprocessor.fit_transform(
        X_train, y_train
    )

    # Transform validation and test datasets
    X_val = preprocessor.transform(X_val)

    X_test = preprocessor.transform(X_test)

    # Return processed datasets
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "test_ids": test_ids,
        "preprocessor": preprocessor,
        "feature_names": X_train.columns.tolist()
    }
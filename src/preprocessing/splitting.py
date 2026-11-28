from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
VALIDATION_SIZE = 0.2

ID_COLUMN = "id"
TARGET_COLUMN = "target"

def split_dataset(
    train_df,
    task,
    validation_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
):
    if task not in ["classification", "regression"]:
        raise ValueError(
            "Task must be classification or regression"
        )

    X = train_df.drop(
        columns=[ID_COLUMN, TARGET_COLUMN]
    )

    y = train_df[TARGET_COLUMN]

    stratify = (
        y if task == "classification" else None
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        shuffle=True,
        stratify=stratify
    )

    return X_train, X_val, y_train, y_val
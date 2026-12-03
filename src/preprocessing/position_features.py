import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .regression_features import POSITION_FAMILIES
from .technical_features import _technical_attributes


def _position_predictors(frame):
    physical = frame[["tinggi_cm", "berat_kg"]].to_numpy(dtype=float)
    physical = np.where(np.isfinite(physical), physical, [178, 73])
    return np.column_stack((_technical_attributes(frame), physical))


def fit_position_imputer(frame):
    known = frame.loc[frame["posisi_utama"].notna()]
    x = _position_predictors(known)
    y = known["posisi_utama"].replace(POSITION_FAMILIES).to_numpy()

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1000 / len(known), max_iter=1000),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    masked_copy_probs = cross_val_predict(
        model, x, y, cv=folds, method="predict_proba"
    )
    return model.fit(x, y), masked_copy_probs


def missing_position_probabilities(model, frame):
    missing = frame["posisi_utama"].isna().to_numpy()
    probabilities = np.zeros((len(frame), len(model.classes_)))
    if missing.any():
        probabilities[missing] = model.predict_proba(
            _position_predictors(frame.loc[missing])
        )
    return probabilities


def fill_missing_positions(model, frame, probabilities):
    missing = frame["posisi_utama"].isna()
    filled = frame.copy()
    filled["posisi_utama"] = filled["posisi_utama"].astype(object)
    filled.loc[missing, "posisi_utama"] = model.classes_[
        probabilities[missing].argmax(axis=1)
    ]
    return filled
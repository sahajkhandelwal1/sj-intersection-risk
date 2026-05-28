"""XGBoost/LightGBM training, evaluation, and SHAP explanation."""

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

FEATURE_COLS = [
    "crash_rate",
    "fatal_count",
    "pedestrian_count",
    "weighted_severity",
    "night_crash_count",
    "has_signal",
    "signal_malfunction_reports",
    "school_proximity_m",
    "speed_limit",
    "road_class_encoded",
    "signal_gap",
    "school_risk",
]

TARGET_COL = "weighted_severity"


def train(
    features: pd.DataFrame,
    target_col: str = TARGET_COL,
    n_folds: int = 5,
) -> tuple[xgb.XGBRegressor, pd.Series]:
    """Train XGBoost regressor with cross-validation.

    Returns (fitted model, out-of-fold predictions).
    """
    X = features[FEATURE_COLS].fillna(0)
    y = features[target_col]

    model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    for train_idx, val_idx in cv.split(X):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])

    model.fit(X, y)
    return model, pd.Series(oof, index=features.index, name="oof_pred")


def compute_risk_scores(
    model: xgb.XGBRegressor,
    features: pd.DataFrame,
) -> pd.Series:
    """Return min-max normalized risk scores in [0, 100]."""
    X = features[FEATURE_COLS].fillna(0)
    raw = model.predict(X)
    lo, hi = raw.min(), raw.max()
    normalized = (raw - lo) / (hi - lo) * 100
    return pd.Series(normalized, index=features.index, name="risk_score")


def explain(
    model: xgb.XGBRegressor,
    features: pd.DataFrame,
) -> tuple[shap.Explainer, np.ndarray]:
    """Compute SHAP values for all intersections."""
    X = features[FEATURE_COLS].fillna(0)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values

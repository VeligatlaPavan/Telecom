"""
XGBoost classifier for fraud detection.
"""
import os
import joblib
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
from loguru import logger
from app.core.config import settings


XGB_MODEL_PATH = os.path.join(settings.MODEL_DIR, "xgboost.pkl")


def train_xgboost(X_train, y_train) -> XGBClassifier:
    """Train XGBoost on pre-scaled features."""
    # Compute scale_pos_weight to handle class imbalance
    import numpy as np
    y_arr = np.array(y_train)
    neg = (y_arr == 0).sum()
    pos = (y_arr == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    joblib.dump(model, XGB_MODEL_PATH)
    logger.info(f"XGBoost trained and saved to {XGB_MODEL_PATH}")
    return model


def load_xgboost() -> XGBClassifier:
    if not os.path.exists(XGB_MODEL_PATH):
        raise FileNotFoundError("XGBoost model not found. Please train models first.")
    return joblib.load(XGB_MODEL_PATH)


def predict_xgboost(X_scaled, model: XGBClassifier = None):
    """Return predicted labels and fraud probabilities."""
    if model is None:
        model = load_xgboost()
    labels = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1]
    return labels, probs

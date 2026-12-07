"""
Model training orchestrator.
Trains Random Forest + XGBoost (if available), evaluates both, and stores metadata.
Does NOT automatically activate models — requires explicit activation.
"""
import numpy as np
from loguru import logger
from typing import Dict, Optional

from app.ml.random_forest import train_random_forest, predict_random_forest
from app.services.anomaly_service import train_isolation_forest
from app.utils.metrics import compute_classification_metrics, select_best_model

try:
    from app.ml.xgboost_model import train_xgboost, predict_xgboost
    XGBOOST_AVAILABLE = True
except (ImportError, Exception):
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed — XGBoost model training will be skipped.")


def train_all_models(
    X_train,
    X_test,
    y_train,
    y_test,
    X_all,  # Full scaled dataset for unsupervised IF training
    use_smote: bool = True,
) -> Dict:
    """
    Train Random Forest and optionally XGBoost classifiers plus Isolation Forest.
    Returns evaluation metrics for both supervised models.
    """
    results = {}

    # ---- SMOTE for class imbalance (optional) ----
    X_tr = X_train
    y_tr = y_train
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            y_arr = np.array(y_train)
            n_minority = (y_arr == 1).sum()
            if n_minority >= 2:
                sm = SMOTE(random_state=42)
                X_tr, y_tr = sm.fit_resample(X_train, y_train)
                logger.info(f"SMOTE applied: {len(y_train)} → {len(y_tr)} samples")
            else:
                logger.warning("Too few fraud samples for SMOTE; skipping.")
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}. Proceeding without oversampling.")

    # ---- Random Forest ----
    logger.info("Training Random Forest...")
    rf_model = train_random_forest(X_tr, y_tr)
    rf_pred, rf_prob = predict_random_forest(X_test, rf_model)
    rf_metrics = compute_classification_metrics(y_test, rf_pred, rf_prob)
    rf_metrics["algorithm"] = "RandomForest"
    rf_metrics["modelName"] = "Random Forest"
    results["random_forest"] = rf_metrics
    logger.info(f"RF metrics: {rf_metrics}")

    # ---- XGBoost (optional) ----
    if XGBOOST_AVAILABLE:
        try:
            logger.info("Training XGBoost...")
            xgb_model = train_xgboost(X_tr, y_tr)
            xgb_pred, xgb_prob = predict_xgboost(X_test, xgb_model)
            xgb_metrics = compute_classification_metrics(y_test, xgb_pred, xgb_prob)
            xgb_metrics["algorithm"] = "XGBoost"
            xgb_metrics["modelName"] = "XGBoost"
            results["xgboost"] = xgb_metrics
            logger.info(f"XGBoost metrics: {xgb_metrics}")

            # Best model selection between RF and XGB
            best = select_best_model(rf_metrics, xgb_metrics, "RandomForest", "XGBoost")
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            best = "RandomForest"
    else:
        logger.info("XGBoost not available — using RandomForest as best model.")
        best = "RandomForest"

    results["best_model"] = best
    logger.info(f"Best model selected: {best}")

    # ---- Isolation Forest (unsupervised) ----
    logger.info("Training Isolation Forest...")
    train_isolation_forest(X_all)
    results["isolation_forest_trained"] = True

    return results

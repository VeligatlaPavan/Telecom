"""
Random Forest classifier for fraud detection.
"""
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from loguru import logger
from app.core.config import settings


RF_MODEL_PATH = os.path.join(settings.MODEL_DIR, "random_forest.pkl")


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """Train Random Forest on pre-scaled features."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    joblib.dump(model, RF_MODEL_PATH)
    logger.info(f"Random Forest trained and saved to {RF_MODEL_PATH}")
    return model


def load_random_forest() -> RandomForestClassifier:
    if not os.path.exists(RF_MODEL_PATH):
        raise FileNotFoundError("Random Forest model not found. Please train models first.")
    return joblib.load(RF_MODEL_PATH)


def predict_random_forest(X_scaled, model: RandomForestClassifier = None):
    """Return predicted labels and fraud probabilities."""
    if model is None:
        model = load_random_forest()
    labels = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1]
    return labels, probs

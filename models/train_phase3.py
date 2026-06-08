import os
import logging
import pickle
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

from config import DATA_PATH, SCALER_PATH, IFOREST_PATH, SCORE_SCALER_PATH, MODELS_DIR
from processing.features import get_model_input

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_phase3():
    """
    Loads telemetry data, engineers features, scales them using the Phase 2 scaler,
    and trains an Isolation Forest model to detect anomalies.
    Saves the iforest and a score normalizer to models/saved/.
    """
    if not os.path.exists(DATA_PATH) or not os.path.exists(SCALER_PATH):
        logger.error("Missing data or Phase 2 scaler. Please run Phase 2 training first.")
        return

    logger.info(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    logger.info("Engineering features...")
    df_features = get_model_input(df)
    df_features = df_features.replace([float("inf"), float("-inf")], float("nan")).dropna()

    if len(df_features) == 0:
        logger.error("No valid data remaining after feature engineering.")
        return

    # Load Phase 2 Scaler
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Scale Data
    logger.info("Scaling features...")
    scaled_data = scaler.transform(df_features)

    # Train Isolation Forest
    logger.info("Training Isolation Forest...")
    # contamination is the expected proportion of outliers. We keep it low since
    # most process behavior is normal. 
    iforest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iforest.fit(scaled_data)

    # Extract raw anomaly scores (-score_samples). Higher = more anomalous.
    logger.info("Normalizing anomaly scores...")
    raw_scores = -iforest.score_samples(scaled_data)
    
    # Fit a MinMaxScaler to compress these raw scores between 0.0 and 1.0
    score_scaler = MinMaxScaler()
    # Reshape for sklearn
    score_scaler.fit(raw_scores.reshape(-1, 1))

    # Save artifacts
    logger.info("Saving models...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(IFOREST_PATH, "wb") as f:
        pickle.dump(iforest, f)
    with open(SCORE_SCALER_PATH, "wb") as f:
        pickle.dump(score_scaler, f)

    logger.info(f"Phase 3 anomaly detection models successfully saved to {MODELS_DIR}.")

if __name__ == "__main__":
    train_phase3()

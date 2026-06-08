import os
import logging
import pickle
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from config import DATA_PATH, SCALER_PATH, KMEANS_PATH, PCA_PATH, MODELS_DIR, N_CLUSTERS
from processing.features import get_model_input

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_phase2():
    """
    Loads raw telemetry data, engineers features, and trains the Phase 2
    unsupervised models (Scaler, KMeans, PCA).
    Saves the trained pipelines to models/saved/.
    """
    if not os.path.exists(DATA_PATH):
        logger.error(f"Data file not found at {DATA_PATH}. Please run the app and gather data first.")
        return

    logger.info(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    if len(df) < 100:
        logger.warning(f"Only {len(df)} rows found. Models may not generalize well. Collecting more data is recommended.")
    
    logger.info("Engineering features...")
    df_features = get_model_input(df)
    
    # Drop any remaining NaNs or infinite values that might have been created
    df_features = df_features.replace([float("inf"), float("-inf")], float("nan")).dropna()

    if len(df_features) == 0:
        logger.error("No valid data remaining after feature engineering.")
        return
        
    logger.info(f"Training on {len(df_features)} valid rows with features: {list(df_features.columns)}")

    # 1. Feature Scaling
    logger.info("Training StandardScaler...")
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_features)

    # 2. KMeans Clustering
    logger.info(f"Training KMeans with {N_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init="auto")
    kmeans.fit(scaled_data)

    # 3. PCA (Dimensionality Reduction for Visualization)
    logger.info("Training PCA for 2D visualization...")
    pca = PCA(n_components=2, random_state=42)
    pca.fit(scaled_data)

    # Ensure save directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Save artifacts
    logger.info("Saving models...")
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(KMEANS_PATH, "wb") as f:
        pickle.dump(kmeans, f)
    with open(PCA_PATH, "wb") as f:
        pickle.dump(pca, f)

    logger.info(f"Models successfully saved to {MODELS_DIR}.")
    logger.info("Phase 2 training complete!")

if __name__ == "__main__":
    train_phase2()

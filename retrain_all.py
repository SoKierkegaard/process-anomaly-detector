import os
import sys
import logging

# Ensure the script runs from the project root so imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.train_phase2 import train_phase2
from models.train_phase3 import train_phase3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def retrain_all():
    """
    A single convenience script to retrain both Phase 2 (Unsupervised Profiling)
    and Phase 3 (Anomaly Detection) models.
    """
    logger.info("==================================================")
    logger.info("Starting Full Model Retraining Pipeline...")
    logger.info("==================================================")
    
    logger.info("\n--- Step 1: Retraining Phase 2 (Scaler, KMeans, PCA) ---")
    try:
        train_phase2()
    except Exception as e:
        logger.error(f"Failed to train Phase 2: {e}")
        return

    logger.info("\n--- Step 2: Retraining Phase 3 (Isolation Forest) ---")
    try:
        train_phase3()
    except Exception as e:
        logger.error(f"Failed to train Phase 3: {e}")
        return

    logger.info("\n==================================================")
    logger.info("All Unsupervised Models Successfully Retrained!")
    logger.info("You can now refresh Streamlit or let the auto-refresh reload the models.")
    logger.info("==================================================")

if __name__ == "__main__":
    retrain_all()

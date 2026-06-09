"""
config.py — Single source of truth for numeric constants and file paths.
No magic numbers anywhere else in the project; change everything here.
"""

import os

# ── Sampling ──────────────────────────────────────────────────────────────────
SAMPLING_INTERVAL_MIN: float = 2.0  # seconds  (lower bound of random interval)
SAMPLING_INTERVAL_MAX: float = 5.0  # seconds  (upper bound of random interval)
DELTA_THRESHOLD: float = 0.03  # 3 %  — minimum relative change to trigger a flush
FLUSH_TIMEOUT: float = 30.0  # seconds  — force-flush even without a delta

# ── Anomaly Detection ─────────────────────────────────────────────────────────
ANOMALY_SCORE_CUTOFF: float = 0.65  # Isolation Forest score ≥ this → flagged
N_CLUSTERS: int = 4  # K-Means cluster count

# ── Active Learning ───────────────────────────────────────────────────────────
UNCERTAINTY_BAND: float = 0.15  # |score - 0.5| ≤ this → "uncertain" for SHAP

# ── MLP Training ─────────────────────────────────────────────────────────────
MLP_EPOCHS: int = 250
MLP_BATCH_SIZE: int = 32
MLP_LR: float = 1e-3
MLP_DROPOUT: float = 0.3

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_DIR: str = os.path.join(BASE_DIR, "data")
MODELS_DIR: str = os.path.join(BASE_DIR, "models", "saved")

DATA_PATH: str = os.path.join(DATA_DIR, "process_data.csv")
LABELS_PATH: str = os.path.join(DATA_DIR, "labels.csv")
SCALER_PATH: str = os.path.join(MODELS_DIR, "scaler.pkl")
KMEANS_PATH: str = os.path.join(MODELS_DIR, "kmeans.pkl")
PCA_PATH: str = os.path.join(MODELS_DIR, "pca.pkl")
IFOREST_PATH: str = os.path.join(MODELS_DIR, "iforest.pkl")
SCORE_SCALER_PATH: str = os.path.join(MODELS_DIR, "score_scaler.pkl")
MLP_PATH: str = os.path.join(MODELS_DIR, "mlp_classifier.pt")

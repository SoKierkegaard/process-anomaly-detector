# 🔬 Intelligent Process Anomaly Detector

An advanced, real-time machine learning dashboard built with Streamlit that monitors operating system processes, profiles their behavior, detects anomalies, and uses Human-in-the-Loop Active Learning to train a custom PyTorch Neural Network.

## 🌟 Key Features

* **📡 Live OS Telemetry:** Tracks CPU %, RAM, and Thread count for all active Windows processes in real-time using `psutil`.
* **📊 Unsupervised Profiling:** Uses **K-Means Clustering** and **PCA** to group processes into recognizable behavioral profiles (e.g., Background Services, Heavy Applications).
* **🚨 Anomaly Detection:** Utilizes an **Isolation Forest** model to assign an anomaly score (0.0 to 1.0) to every process, instantly flagging weird resource spikes.
* **🧠 Active Learning & Explainability:** Uses **SHAP** values to explain *why* a process is anomalous. The system asks for human feedback on "uncertain" processes to build a labeled dataset.
* **🤖 Deep Supervised Classification:** Trains a custom **PyTorch Multi-Layer Perceptron (MLP)** directly in the browser based on your feedback, creating a highly personalized anomaly classifier.

---

## 🏗️ Architecture & Pipeline

The project is built in 5 continuous phases:

1. **Phase 1: Telemetry** — A background worker thread continuously buffers live process data.
2. **Phase 2: Profiling** — Processes are scaled and clustered using `scikit-learn` K-Means.
3. **Phase 3: Anomaly Scoring** — An Isolation Forest flags statistically rare processes.
4. **Phase 4: SHAP Feedback** — Processes in the "uncertainty band" (score ~0.5) are presented to the user for manual labeling (Normal/Suspicious).
5. **Phase 5: Neural Network** — A PyTorch MLP learns from the user's `labels.csv` database to provide definitive real-time classifications.

---

## 🚀 Installation & Setup

### Prerequisites
* Python 3.9+
* Windows OS (optimized for Windows process tracking)

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/process-anomaly-detector.git
cd process-anomaly-detector
```

### 2. Install Dependencies
It is recommended to use a virtual environment.
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```

---

## 📖 Usage Guide

1. **Start the App:** Once Streamlit starts, navigate to the **Live Telemetry** tab to ensure data is flowing.
2. **Train Base Models:** The dashboard requires base unsupervised models to function. Run the retraining script in a separate terminal:
   ```bash
   python retrain_all.py
   ```
3. **Provide Feedback:** Go to the **SHAP Feedback** tab. Wait for an uncertain process to appear, analyze its resource usage, and click **Normal** or **Suspicious**. You can also use the **Manual Override** expander to force-label specific running processes.
4. **Train the Neural Net:** Once you have at least 5 labels (with a mix of Normal and Suspicious), go to the **Neural Net Classifier** tab and click **Start Live Training** to watch the PyTorch model learn in real-time!

---

## 🛠️ Tech Stack
* **UI Framework:** Streamlit
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, PyTorch, SHAP
* **System Metrics:** Psutil

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).

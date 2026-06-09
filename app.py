import time
import logging
import os
import pickle
import pandas as pd
import torch

import streamlit as st

from telemetry import TelemetryWorker
from config import SAMPLING_INTERVAL_MAX, SCALER_PATH, KMEANS_PATH, PCA_PATH, IFOREST_PATH, SCORE_SCALER_PATH, ANOMALY_SCORE_CUTOFF, UNCERTAINTY_BAND, LABELS_PATH, MLP_PATH, MLP_EPOCHS
from processing.features import get_model_input
from dashboard.visuals import render_pca_scatter, render_cluster_breakdown
from models.neural_net import ProcessClassifierMLP, train_model_generator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Process Anomaly Detector",
    page_icon="",
    layout="wide",
)

# ── Session-scoped telemetry worker ──────────────────────────────────────────
if "worker" not in st.session_state or not hasattr(st.session_state["worker"], "_history"):
    if "worker" in st.session_state:
        try:
            st.session_state["worker"].stop()
        except:
            pass
    worker = TelemetryWorker()
    worker.start()
    st.session_state["worker"] = worker

worker: TelemetryWorker = st.session_state["worker"]

# ── Sync callbacks ────────────────────────────────────────────────────────────
def sync_pause(source_key: str):
    new_val = st.session_state[source_key]
    for k in ["t1_pause", "t2_pause", "t3_pause", "t4_pause", "t5_pause"]:
        st.session_state[k] = new_val

# ── Load ML Models (Phase 2 & 3) ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Loads Phase 2 models from disk if available."""
    models = {}
    if os.path.exists(SCALER_PATH) and os.path.exists(KMEANS_PATH) and os.path.exists(PCA_PATH):
        with open(SCALER_PATH, "rb") as f: models['scaler'] = pickle.load(f)
        with open(KMEANS_PATH, "rb") as f: models['kmeans'] = pickle.load(f)
        with open(PCA_PATH, "rb") as f: models['pca'] = pickle.load(f)
    if os.path.exists(IFOREST_PATH) and os.path.exists(SCORE_SCALER_PATH):
        with open(IFOREST_PATH, "rb") as f: models['iforest'] = pickle.load(f)
        with open(SCORE_SCALER_PATH, "rb") as f: models['score_scaler'] = pickle.load(f)
    if os.path.exists(MLP_PATH) and os.path.exists(SCALER_PATH):
        try:
            mlp = ProcessClassifierMLP(input_dim=7)
            mlp.load_state_dict(torch.load(MLP_PATH, weights_only=True))
            mlp.eval()
            models['mlp'] = mlp
        except Exception as e:
            logging.error(f"Failed to load MLP: {e}")
    return models

models = load_models()
scaler = models.get('scaler')
kmeans = models.get('kmeans')
pca = models.get('pca')
iforest = models.get('iforest')
score_scaler = models.get('score_scaler')
mlp = models.get('mlp')

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Intelligent Process Anomaly Detector")
st.markdown(
    "Telemetry + K-Means + Isolation Forest + PyTorch MLP"
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_telemetry, tab_profiling, tab_anomaly, tab_feedback, tab_neural_net = st.tabs(
    ["Live Telemetry", "Profiling & Clusters", "Anomaly Scores", "SHAP Feedback", "Neural Net Classifier"]
)

# ── Tab 1 — Live Telemetry (Phase 1) ─────────────────────────────────────────
with tab_telemetry:
    col_meta, col_ctrl = st.columns([3, 1])

    with col_meta:
        st.subheader("Live process feed")
        st.markdown(
            "Rows appear only when a process changes by **≥ 3 %** in RAM, CPU, "
            "or thread count — or when the 30 s force-flush fires."
        )

    with col_ctrl:
        n_rows = st.slider(
            "Rows to display", min_value=20, max_value=500, value=100, step=10, key="t1_nrows"
        )
        sort_col = st.selectbox(
            "Sort by", options=["timestamp", "cpu_percent", "ram_mb", "threads"], key="t1_sort"
        )
        st.toggle("Pause Auto-Refresh", key="t1_pause", on_change=sync_pause, args=("t1_pause",))
        
        save_csv = st.toggle("Save Data to CSV", value=False, key="t1_save_csv")
        worker.save_to_csv = save_csv

    st.divider()

    df = worker.get_latest(n=n_rows)

    if df.empty:
        st.info("Waiting for first telemetry batch… (up to 5 s)")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Processes tracked", df["pid"].nunique())
        m2.metric("Avg CPU %", f"{df['cpu_percent'].mean():.2f}")
        m3.metric("Avg RAM MB", f"{df['ram_mb'].mean():.1f}")
        m4.metric("Total rows buffered", len(df))

        st.dataframe(
            (
                df.sort_values(sort_col, ascending=(sort_col == "timestamp")).iloc[::-1]
                if sort_col == "timestamp"
                else df.sort_values(sort_col, ascending=False)
            ),
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp": st.column_config.NumberColumn("Epoch", format="%.3f"),
                "pid": st.column_config.NumberColumn("PID"),
                "name": st.column_config.TextColumn("Process"),
                "ram_mb": st.column_config.NumberColumn("RAM (MB)", format="%.2f"),
                "cpu_percent": st.column_config.NumberColumn("CPU %", format="%.2f"),
                "threads": st.column_config.NumberColumn("Threads"),
                "age": st.column_config.NumberColumn("Age (s)", format="%.1f"),
            },
        )

# ── Tab 2 — Profiling & Clusters (Phase 2) ───────────────────────────────────
with tab_profiling:
    col_t2_title, col_t2_pause = st.columns([3, 1])
    with col_t2_title:
        st.subheader("Real-time Process Clustering")
    with col_t2_pause:
        st.toggle("Pause Auto-Refresh", key="t2_pause", on_change=sync_pause, args=("t2_pause",))
    
    if scaler is None or kmeans is None or pca is None:
        st.warning("Phase 2 models not found. Please run `python models/train_phase2.py` first.")
    else:
        df_cluster = worker.get_latest(n=300)
        
        if len(df_cluster) < 10:
            st.info("Waiting for more telemetry data to perform clustering...")
        else:
            df_features = get_model_input(df_cluster)
            valid_idx = df_features.dropna().index
            df_features = df_features.loc[valid_idx]
            df_display = df_cluster.loc[valid_idx].copy()
            
            if not df_features.empty:
                scaled_data = scaler.transform(df_features)
                df_display["cluster"] = kmeans.predict(scaled_data)
                
                pca_data = pca.transform(scaled_data)
                df_display["pca_x"] = pca_data[:, 0]
                df_display["pca_y"] = pca_data[:, 1]
                
                c1, c2 = st.columns([2, 1])
                with c1:
                    render_pca_scatter(df_display)
                with c2:
                    st.markdown("### Cluster Distribution")
                    render_cluster_breakdown(df_display)
                
                with st.expander("View Clustered Data Table"):
                    st.dataframe(df_display[["name", "pid", "cpu_percent", "ram_mb", "cluster"]], use_container_width=True)

# ── Tab 3 — Anomaly Scores (Phase 3) ─────────────────────────────────────────
with tab_anomaly:
    col_t3_title, col_t3_pause = st.columns([3, 1])
    with col_t3_title:
        st.subheader("Unsupervised Anomaly Detection (Isolation Forest)")
    with col_t3_pause:
        st.toggle("Pause Auto-Refresh", key="t3_pause", on_change=sync_pause, args=("t3_pause",))
    st.markdown(f"Flagging processes with anomaly scores **$\ge {ANOMALY_SCORE_CUTOFF}$**")
    
    if scaler is None or iforest is None or score_scaler is None:
        st.warning("Phase 3 models not found. Please run `python models/train_phase3.py` first.")
    else:
        if not st.session_state.get("t3_pause", False):
            df_anomaly = worker.get_latest(n=200)
        else:
            df_anomaly = worker.get_latest(n=200)
        
        if len(df_anomaly) < 10:
            st.info("Waiting for telemetry...")
        else:
            df_features = get_model_input(df_anomaly)
            valid_idx = df_features.dropna().index
            df_features = df_features.loc[valid_idx]
            df_display = df_anomaly.loc[valid_idx].copy()
            
            if not df_features.empty:
                # Scale
                scaled_data = scaler.transform(df_features)
                
                # Get raw negative scores and flip them
                raw_scores = -iforest.score_samples(scaled_data)
                
                # Normalize 0.0 - 1.0 using the fitted score_scaler
                norm_scores = score_scaler.transform(raw_scores.reshape(-1, 1)).flatten()
                
                df_display["anomaly_score"] = norm_scores
                
                # Find anomalies
                df_flagged = df_display[df_display["anomaly_score"] >= ANOMALY_SCORE_CUTOFF].sort_values("anomaly_score", ascending=False)
                
                if df_flagged.empty:
                    st.success("System stable. No highly anomalous processes detected right now.")
                else:
                    st.error(f"Detected {len(df_flagged)} anomalous processes!")
                    for _, row in df_flagged.iterrows():
                        st.warning(f"**{row['name']}** (PID: {row['pid']}) — Score: {row['anomaly_score']:.3f} | CPU: {row['cpu_percent']}% | RAM: {row['ram_mb']}MB")
                
                st.markdown("### Recent Process Scores")
                st.dataframe(
                    df_display[["name", "pid", "anomaly_score", "cpu_percent", "ram_mb", "threads"]].sort_values("anomaly_score", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "anomaly_score": st.column_config.ProgressColumn(
                            "Anomaly Score",
                            format="%.3f",
                            min_value=0.0,
                            max_value=1.0,
                        )
                    }
                )

# ── Tab 4 — SHAP Feedback (Phase 4) ──────────────────────────────────────────
with tab_feedback:
    st.subheader("Human-in-the-Loop Active Learning")
    col_title, col_pause = st.columns([3, 1])
    with col_title:
        st.markdown(f"Help the AI learn by labeling processes it is uncertain about (Score $\pm {UNCERTAINTY_BAND}$ from 0.5).")
    with col_pause:
        st.toggle("Pause Auto-Refresh", key="t4_pause", on_change=sync_pause, args=("t4_pause",))
    
    if scaler is None or iforest is None or score_scaler is None:
        st.warning("Phase 3 models not found. Anomaly detection must be running for Active Learning.")
    else:
        df_feedback = worker.get_latest(n=200)
        
        if len(df_feedback) < 10:
            st.info("Waiting for telemetry...")
        else:
            df_features = get_model_input(df_feedback)
            valid_idx = df_features.dropna().index
            df_features = df_features.loc[valid_idx]
            df_display = df_feedback.loc[valid_idx].copy()
            
            if not df_features.empty:
                scaled_data = scaler.transform(df_features)
                raw_scores = -iforest.score_samples(scaled_data)
                norm_scores = score_scaler.transform(raw_scores.reshape(-1, 1)).flatten()
                df_display["anomaly_score"] = norm_scores
                
                with st.expander("Manual Override: Label Any Process", expanded=False):
                    st.markdown("Select any currently running process to manually assign it a Normal or Suspicious label. Useful for bootstrapping obvious anomalies.")
                    
                    # Group by PID to get the latest snapshot of each process
                    df_latest_pids = df_display.drop_duplicates(subset=['pid'], keep='last').sort_values("anomaly_score", ascending=False)
                    
                    def format_process(pid):
                        row = df_latest_pids[df_latest_pids['pid'] == pid].iloc[0]
                        return f"{row['name']} (PID: {row['pid']}) - CPU: {row['cpu_percent']}% - RAM: {row['ram_mb']}MB - Score: {row['anomaly_score']:.3f}"
                    
                    selected_pid = st.selectbox("Select a process:", df_latest_pids['pid'].tolist(), format_func=format_process, key="manual_select")
                    
                    if selected_pid is not None:
                        # Get the exact row index for the selected PID
                        selected_idx = df_latest_pids[df_latest_pids['pid'] == selected_pid].index[0]
                        selected_row = df_display.loc[selected_idx]
                        selected_features = df_features.loc[[selected_idx]]
                        
                        col_m1, col_m2 = st.columns([2, 1])
                        with col_m1:
                            st.dataframe(selected_features.T, use_container_width=True, column_config={"0": "Value"})
                        with col_m2:
                            def save_manual_label(label: int):
                                row_dict = {"name": selected_row['name'], "pid": selected_row['pid']}
                                row_dict.update(selected_features.iloc[0].to_dict())
                                row_dict["label"] = label
                                df_save = pd.DataFrame([row_dict])
                                
                                from config import LABELS_PATH
                                write_header = not os.path.exists(LABELS_PATH)
                                df_save.to_csv(LABELS_PATH, mode="a", header=write_header, index=False)
                                st.toast(f"Manually saved label '{label}' for {selected_row['name']}!")
                            
                            st.markdown("<br>", unsafe_allow_html=True)
                            if st.button("Force Normal", use_container_width=True, key="btn_force_0"):
                                save_manual_label(0)
                            if st.button("Force Suspicious", use_container_width=True, key="btn_force_1"):
                                save_manual_label(1)
                
                # Filter for uncertainty band
                lower_bound = 0.5 - UNCERTAINTY_BAND
                upper_bound = 0.5 + UNCERTAINTY_BAND
                
                df_uncertain = df_display[
                    (df_display["anomaly_score"] >= lower_bound) & 
                    (df_display["anomaly_score"] <= upper_bound)
                ].sort_values("anomaly_score", key=lambda x: abs(x - 0.5))
                
                if df_uncertain.empty:
                    st.success("The AI is highly confident about all recent processes. No feedback needed right now.")
                else:
                    # Pick the one closest to 0.5 (the most uncertain)
                    target_row = df_uncertain.iloc[0]
                    target_features = df_features.loc[[target_row.name]]
                    
                    st.info(f"**Target Process:** `{target_row['name']}` (PID {target_row['pid']}) — Anomaly Score: **{target_row['anomaly_score']:.3f}**")
                    
                    c1, c2 = st.columns(2)
                    with c1:
                        # We must delay import of render_shap_explanation to avoid circular dependencies if any
                        from dashboard.feedback import render_shap_explanation
                        render_shap_explanation(iforest, scaler, target_features)
                    
                    with c2:
                        st.markdown("### Is this normal?")
                        st.write("Does this resource consumption look expected for this program?")
                        
                        # Transpose the features for a cleaner vertical table display
                        st.dataframe(target_features.T, use_container_width=True, column_config={"0": "Value"})
                        
                        col_btn1, col_btn2 = st.columns(2)
                        
                        def save_label(label: int):
                            row_dict = {"name": target_row['name'], "pid": target_row['pid']}
                            row_dict.update(target_features.iloc[0].to_dict())
                            row_dict["label"] = label
                            df_save = pd.DataFrame([row_dict])
                            
                            from config import LABELS_PATH
                            write_header = not os.path.exists(LABELS_PATH)
                            df_save.to_csv(LABELS_PATH, mode="a", header=write_header, index=False)
                            st.toast(f"Saved label '{label}' for {target_row['name']}!")
                            
                        if col_btn1.button("Normal", use_container_width=True):
                            save_label(0)
                        if col_btn2.button("Suspicious", use_container_width=True):
                            save_label(1)

    st.divider()
    st.subheader("Manage Saved Labels")
    if os.path.exists(LABELS_PATH):
        df_labels_view = pd.read_csv(LABELS_PATH)
        if not df_labels_view.empty:
            st.markdown("You can delete incorrect labels by selecting rows on the left and pressing Delete, or editing values directly.")
            edited_df = st.data_editor(df_labels_view, num_rows="dynamic", use_container_width=True, key="label_editor")
            
            c_save, c_danger = st.columns([1, 1])
            with c_save:
                if st.button("Save Label Edits", use_container_width=True):
                    edited_df.to_csv(LABELS_PATH, index=False)
                    st.success("Labels updated successfully!")
                    time.sleep(1)
                    st.rerun()
            
            with c_danger:
                with st.expander("Danger Zone", expanded=False):
                    if st.button("Delete All Labels", use_container_width=True):
                        st.session_state["confirm_delete_all"] = True
                    
                    if st.session_state.get("confirm_delete_all", False):
                        st.warning("Are you completely sure? This cannot be undone.")
                        c_yes, c_no = st.columns(2)
                        if c_yes.button("Yes, Delete All", type="primary", use_container_width=True):
                            os.remove(LABELS_PATH)
                            st.session_state["confirm_delete_all"] = False
                            st.success("All labels deleted.")
                            time.sleep(1)
                            st.rerun()
                        if c_no.button("Cancel", use_container_width=True):
                            st.session_state["confirm_delete_all"] = False
                            st.rerun()
        else:
            st.info("No labels saved yet.")
    else:
        st.info("No labels saved yet.")


# ── Tab 5 — Neural Net Classifier (Phase 5) ──────────────────────────────────
with tab_neural_net:
    col_t5_title, col_t5_pause = st.columns([3, 1])
    with col_t5_title:
        st.subheader("Deep Supervised Classification")
    with col_t5_pause:
        st.toggle("Pause Auto-Refresh", key="t5_pause", on_change=sync_pause, args=("t5_pause",))
    st.markdown("Train a PyTorch Neural Network directly on your custom feedback.")

    # Show dataset status
    if os.path.exists(LABELS_PATH):
        df_labels = pd.read_csv(LABELS_PATH)
        st.success(f"Found {len(df_labels)} labeled examples in `labels.csv`.")
        
        # Check staleness
        if os.path.exists(MLP_PATH):
            labels_mtime = os.path.getmtime(LABELS_PATH)
            mlp_mtime = os.path.getmtime(MLP_PATH)
            if labels_mtime > mlp_mtime:
                st.warning("New labels are available! Retrain the network to include your latest feedback.")
            else:
                st.success("Model is up-to-date with your latest labels.")
        else:
            st.warning("No model found. Please train the network.")
    else:
        df_labels = pd.DataFrame()
        st.warning("No labeled data found. Please provide feedback in the SHAP Feedback tab first.")

    st.divider()

    c_train, c_metrics = st.columns([1, 2])
    
    with c_train:
        st.markdown("### Retrain Network")
        if st.button("Start Live Training", disabled=len(df_labels) < 5, use_container_width=True):
            st.session_state["is_training"] = True # Pause auto-refresh during training
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            loss_chart = st.empty()
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            m1 = metric_col1.empty()
            m2 = metric_col2.empty()
            m3 = metric_col3.empty()
            m4 = metric_col4.empty()
            
            loss_history = []
            
            for epoch, loss, metrics in train_model_generator():
                if epoch == -1:
                    st.error(metrics.get("error", "Unknown error during training."))
                    break
                
                # Check if it's the final success yield
                if "success" in metrics:
                    st.success(metrics["success"])
                    st.session_state["is_training"] = False # Resume
                    # Clear cache to reload the new model immediately
                    st.cache_resource.clear()
                    time.sleep(2)
                    st.rerun()
                    break
                
                # Update progress
                progress_bar.progress(epoch / float(MLP_EPOCHS))
                status_text.text(f"Training Epoch {epoch} / {MLP_EPOCHS}... Loss: {loss:.4f}")
                
                # Update chart
                loss_history.append(loss)
                loss_chart.line_chart(loss_history)
                
                # Update metrics
                m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                m2.metric("Precision", f"{metrics['precision']:.2%}")
                m3.metric("Recall", f"{metrics['recall']:.2%}")
                m4.metric("F1-Score", f"{metrics['f1']:.2%}")
                
                # Small sleep to animate smoothly
                time.sleep(0.05)
        elif not st.session_state.get("is_training", False):
            metrics_path = os.path.join(os.path.dirname(MLP_PATH), "mlp_metrics.json")
            if os.path.exists(metrics_path):
                import json
                with open(metrics_path, "r", encoding="utf-8") as f:
                    try:
                        data = json.load(f)
                        st.markdown("#### Last Training Run")
                        st.line_chart(data.get("loss_history", []))
                        
                        m1, m2, m3, m4 = st.columns(4)
                        metrics = data.get("metrics", {})
                        m1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
                        m2.metric("Precision", f"{metrics.get('precision', 0):.2%}")
                        m3.metric("Recall", f"{metrics.get('recall', 0):.2%}")
                        m4.metric("F1-Score", f"{metrics.get('f1', 0):.2%}")
                    except Exception as e:
                        st.error(f"Could not load previous training metrics: {e}")
                
    with c_metrics:
        st.markdown("### Live Model Inference")
        if mlp is None or scaler is None:
            st.info("Train the model first to unlock live inference.")
        else:
            df_live = worker.get_latest(n=100)
            if df_live.empty:
                st.info("Waiting for live telemetry...")
            else:
                df_features = get_model_input(df_live)
                valid_idx = df_features.dropna().index
                if not valid_idx.empty:
                    df_features = df_features.loc[valid_idx]
                    df_display = df_live.loc[valid_idx].copy()
                    
                    # Scale
                    X_scaled = scaler.transform(df_features).astype("float32")
                    X_tensor = torch.tensor(X_scaled)
                    
                    with torch.no_grad():
                        probs = mlp(X_tensor).numpy().flatten()
                        
                    df_display["suspicious_prob"] = probs
                    
                    df_flagged = df_display[df_display["suspicious_prob"] >= 0.5].sort_values("suspicious_prob", ascending=False)
                    
                    if df_flagged.empty:
                        st.success("Neural Network says: All systems normal.")
                    else:
                        st.error(f"Neural Network flagged {len(df_flagged)} suspicious processes!")
                        
                    st.dataframe(
                        df_display[["name", "pid", "suspicious_prob", "cpu_percent", "ram_mb", "threads"]].sort_values("suspicious_prob", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "suspicious_prob": st.column_config.ProgressColumn(
                                "NN Suspicion %",
                                format="%.2f",
                                min_value=0.0,
                                max_value=1.0,
                            )
                        }
                    )

# ── Auto-refresh ──────────────────────────────────────────────────────────────
if not st.session_state.get('is_training', False) and not st.session_state.get('t1_pause', False):
    time.sleep(SAMPLING_INTERVAL_MAX)
    st.rerun()

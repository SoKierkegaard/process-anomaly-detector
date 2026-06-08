import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import shap

def render_shap_explanation(iforest, scaler, process_features: pd.DataFrame):
    """
    Renders a clear matplotlib bar chart explaining the Isolation Forest's anomaly score 
    for the specific process.
    """
    st.markdown("### Why is the model uncertain?")
    st.write("This chart shows exactly which system metrics pushed the anomaly score higher (red) or lower (blue).")
    
    try:
        # Scale the features
        scaled_data = scaler.transform(process_features)
        
        # Calculate SHAP values
        explainer = shap.TreeExplainer(iforest)
        shap_values = explainer.shap_values(scaled_data)
        
        # Handle shape differences in older/newer SHAP versions
        if isinstance(shap_values, list):
            impacts = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
        else:
            impacts = shap_values[0]
            
        feature_names = process_features.columns.tolist()
        
        # For scikit-learn IsolationForest, lower scores are more anomalous.
        # So a negative SHAP value pushes the score DOWN (making it more anomalous).
        # We will flip the sign so positive = "Pushing towards Anomaly" for easier user reading.
        impacts = -1 * np.array(impacts)
        
        # Sort by absolute impact
        sort_idx = np.argsort(np.abs(impacts))
        sorted_impacts = impacts[sort_idx]
        sorted_features = [feature_names[i] for i in sort_idx]
        
        # Red if pushing towards anomaly (>0), Blue if pushing towards normal (<0)
        colors = ['#ff4d4d' if x > 0 else '#4da6ff' for x in sorted_impacts]
        
        fig, ax = plt.subplots(figsize=(8, 4))
        plt.style.use("dark_background" if st.get_option("theme.base") == "dark" else "default")
        
        ax.barh(sorted_features, sorted_impacts, color=colors)
        ax.set_xlabel("Impact on Anomaly Score (Positive = More Suspicious)")
        ax.set_title("Local Feature Importance")
        
        # Clean up borders
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Could not generate SHAP explanation: {e}")

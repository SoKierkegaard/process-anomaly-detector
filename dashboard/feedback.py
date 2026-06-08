import pandas as pd
import numpy as np
import streamlit as st
import shap
import plotly.express as px

def render_shap_explanation(iforest, scaler, process_features: pd.DataFrame):
    """
    Renders an interactive Plotly bar chart explaining the Isolation Forest's anomaly score 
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
        
        # Create a dataframe for plotly
        df_shap = pd.DataFrame({
            "Feature": feature_names,
            "Impact": impacts,
            "Absolute Impact": np.abs(impacts)
        })
        
        # Sort by absolute impact
        df_shap = df_shap.sort_values("Absolute Impact", ascending=True)
        
        # Determine color
        df_shap["Color"] = df_shap["Impact"].apply(lambda x: '#ff4d4d' if x > 0 else '#4da6ff')
        
        fig = px.bar(
            df_shap,
            x="Impact",
            y="Feature",
            orientation='h',
            title="Local Feature Importance",
            color="Color",
            color_discrete_map="identity"
        )
        
        fig.update_layout(
            xaxis_title="Impact on Anomaly Score (Positive = More Suspicious)",
            yaxis_title=None,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Could not generate SHAP explanation: {e}")

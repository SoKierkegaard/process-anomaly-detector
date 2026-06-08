import pandas as pd
import streamlit as st
import plotly.express as px

def render_pca_scatter(df: pd.DataFrame):
    """
    Renders an interactive 2D scatter plot of the PCA components colored by Cluster.
    """
    if df.empty or "pca_x" not in df.columns or "pca_y" not in df.columns or "cluster" not in df.columns:
        st.warning("Not enough data to render PCA map.")
        return

    df["Cluster_Label"] = df["cluster"].apply(lambda x: f"Cluster {x}")

    fig = px.scatter(
        df, 
        x="pca_x", 
        y="pca_y", 
        color="Cluster_Label",
        hover_data={
            "pca_x": False, 
            "pca_y": False, 
            "Cluster_Label": False,
            "name": True, 
            "pid": True, 
            "cpu_percent": True, 
            "ram_mb": True
        },
        title="Real-Time Process Clusters (PCA Space)",
        labels={"pca_x": "Principal Component 1", "pca_y": "Principal Component 2"}
    )
    
    fig.update_layout(
        legend_title_text="Profiles",
        margin=dict(l=0, r=0, t=40, b=0),
    )

    st.plotly_chart(fig, use_container_width=True)

def render_cluster_breakdown(df: pd.DataFrame):
    """
    Renders a breakdown of process counts per cluster using Plotly.
    """
    if df.empty or "cluster" not in df.columns:
        return
        
    counts = df["cluster"].value_counts().sort_index().reset_index()
    counts.columns = ["Cluster", "Process Count"]
    counts["Cluster"] = counts["Cluster"].apply(lambda x: f"Cluster {x}")
    
    fig = px.bar(
        counts, 
        x="Cluster", 
        y="Process Count",
        text="Process Count"
    )
    
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis_title=None
    )

    st.plotly_chart(fig, use_container_width=True)

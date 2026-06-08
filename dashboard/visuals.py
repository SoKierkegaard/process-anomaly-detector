import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import streamlit as st

def render_pca_scatter(df: pd.DataFrame):
    """
    Renders a 2D scatter plot of the PCA components colored by Cluster.
    """
    if df.empty or "pca_x" not in df.columns or "pca_y" not in df.columns or "cluster" not in df.columns:
        st.warning("Not enough data to render PCA map.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Apply modern styling
    sns.set_style("darkgrid")
    
    # Draw scatter
    sns.scatterplot(
        data=df, 
        x="pca_x", 
        y="pca_y", 
        hue="cluster", 
        palette="Set2",
        alpha=0.8,
        s=60,
        ax=ax
    )
    
    ax.set_title("Real-Time Process Clusters (PCA Space)", fontsize=14, pad=15)
    ax.set_xlabel("Principal Component 1", fontsize=11)
    ax.set_ylabel("Principal Component 2", fontsize=11)
    
    # Format legend
    handles, labels = ax.get_legend_handles_labels()
    # seaborn sometimes adds the title to the labels list in newer versions, handle safely
    clean_labels = [f"Cluster {lbl}" for lbl in labels if str(lbl).isdigit()]
    clean_handles = handles[-len(clean_labels):] if len(clean_labels) < len(handles) else handles
    
    ax.legend(handles=clean_handles, labels=clean_labels, title="Profiles")
    
    # Render in Streamlit
    st.pyplot(fig)

def render_cluster_breakdown(df: pd.DataFrame):
    """
    Renders a breakdown of process counts per cluster.
    """
    if df.empty or "cluster" not in df.columns:
        return
        
    counts = df["cluster"].value_counts().sort_index().reset_index()
    counts.columns = ["Cluster", "Process Count"]
    counts["Cluster"] = counts["Cluster"].apply(lambda x: f"Cluster {x}")
    
    # We use Streamlit's native bar chart for a clean interactive look
    st.bar_chart(counts.set_index("Cluster"))

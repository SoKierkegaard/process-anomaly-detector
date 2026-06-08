import pandas as pd
import numpy as np

# A basic heuristic list of common interactive desktop applications.
# Processes not in this list will be flagged as is_background = 1.
INTERACTIVE_APPS = {
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "iexplore.exe",
    "explorer.exe",
    "code.exe", "pycharm64.exe", "idea64.exe", "devenv.exe", "datagrip64.exe",
    "discord.exe", "spotify.exe", "slack.exe", "teams.exe", "zoom.exe",
    "steam.exe", "obs64.exe", "vlc.exe",
    "notepad.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe",
    "excel.exe", "winword.exe", "powerpnt.exe"
}

# The final list of features that the models will use for training and inference.
MODEL_FEATURES = [
    "ram_mb", 
    "cpu_percent", 
    "threads", 
    "age", 
    "cpu_per_thread", 
    "ram_growth_velocity", 
    "is_background"
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame of raw telemetry (e.g., from process_data.csv) 
    and appends engineered features required for machine learning.
    
    Returns a new DataFrame with the engineered columns added.
    """
    if df.empty:
        return df

    # Work on a copy to avoid SettingWithCopyWarning
    df_feat = df.copy()

    # 1. CPU per thread
    # Identifies computationally dense execution threads.
    df_feat["cpu_per_thread"] = df_feat["cpu_percent"] / df_feat["threads"].clip(lower=1)

    # 2. RAM growth velocity
    # Current RAM relative to historical mean for that specific executable name.
    # Note: In a live stream, this uses the mean of the provided window (e.g., last 500 rows).
    mean_ram = df_feat.groupby("name")["ram_mb"].transform("mean")
    df_feat["ram_growth_velocity"] = df_feat["ram_mb"] / (mean_ram + 1e-5)  # add epsilon to avoid div-by-zero

    # 3. is_background
    # Binary indicator (1 for background, 0 for interactive) based on heuristic name matching.
    df_feat["is_background"] = df_feat["name"].str.lower().apply(
        lambda x: 0 if x in INTERACTIVE_APPS else 1
    )

    # Ensure all numerical columns are float/int
    for col in MODEL_FEATURES:
        if col in df_feat.columns:
            df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce").fillna(0.0)

    return df_feat

def get_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function to extract strictly the feature columns used by the ML models.
    """
    return engineer_features(df)[MODEL_FEATURES]

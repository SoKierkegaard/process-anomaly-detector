import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import LABELS_PATH, SCALER_PATH, MLP_PATH, MLP_EPOCHS, MLP_BATCH_SIZE, MLP_LR, MLP_DROPOUT

class ProcessClassifierMLP(nn.Module):
    def __init__(self, input_dim=7):
        super(ProcessClassifierMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

def train_model_generator():
    """
    Trains the PyTorch MLP on the labels.csv dataset.
    Yields (epoch, loss, metrics_dict) at each step to allow Streamlit to animate.
    """
    if not os.path.exists(LABELS_PATH):
        yield -1, 0.0, {"error": "No labels.csv found. Provide feedback in Tab 4 first."}
        return

    # 1. Load Data
    df = pd.read_csv(LABELS_PATH)
    if len(df) < 5:
        yield -1, 0.0, {"error": "Not enough labeled data. Provide at least 5 feedback labels."}
        return

    # Separate features and labels
    # We drop 'label', and also 'name' and 'pid' if they were added for UI purposes
    drop_cols = ["label"]
    if "name" in df.columns: drop_cols.append("name")
    if "pid" in df.columns: drop_cols.append("pid")
    X_df = df.drop(columns=drop_cols)
    y = df["label"].values.astype(np.float32)

    # 2. Scale Features
    if not os.path.exists(SCALER_PATH):
        yield -1, 0.0, {"error": "Phase 2 Scaler not found. Run Phase 2 first."}
        return
        
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Make sure we have 7 columns as expected
    X_scaled = scaler.transform(X_df).astype(np.float32)

    # Convert to PyTorch Tensors
    X_tensor = torch.tensor(X_scaled)
    y_tensor = torch.tensor(y).unsqueeze(1) # Shape [N, 1]

    # 3. Model Setup
    model = ProcessClassifierMLP(input_dim=X_tensor.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=MLP_LR)

    # Training Loop
    model.train()
    loss_history = []
    for epoch in range(1, MLP_EPOCHS + 1):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate Metrics (using current predictions on the training set for visualization)
        with torch.no_grad():
            preds = (outputs >= 0.5).float().numpy()
            y_true = y_tensor.numpy()
            
            # Use zero_division=0 to prevent warnings early in training if predicting only 0s
            acc = accuracy_score(y_true, preds)
            prec = precision_score(y_true, preds, zero_division=0)
            rec = recall_score(y_true, preds, zero_division=0)
            f1 = f1_score(y_true, preds, zero_division=0)
            
            metrics = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1
            }
        
        loss_history.append(float(loss.item()))
        
        # Yield state to Streamlit
        yield epoch, float(loss.item()), metrics

    # 4. Save the Model
    # Ensure directory exists
    os.makedirs(os.path.dirname(MLP_PATH), exist_ok=True)
    torch.save(model.state_dict(), MLP_PATH)
    
    # Save metrics and history
    metrics_path = os.path.join(os.path.dirname(MLP_PATH), "mlp_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"loss_history": loss_history, "metrics": metrics}, f)
        
    yield MLP_EPOCHS + 1, 0.0, {"success": f"Model saved successfully to {MLP_PATH}"}

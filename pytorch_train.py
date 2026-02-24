"""
pytorch_train.py — Train the same architecture in PyTorch

Architecture: Input(1) -> Linear(32) + ReLU -> Linear(16) + ReLU -> Linear(1)
Task: Predict atmospheric density from altitude

Outputs:
    saved_models/pytorch_model.pth         — trained state_dict
    saved_models/pytorch_predictions.json   — predictions on test inputs
"""

import json
import os
import csv
import numpy as np
import torch
import torch.nn as nn

# ── Model Definition ──
# This MUST match tfjs_train.js exactly: [1] -> [32, relu] -> [16, relu] -> [1]
class AtmosphereNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def load_data(csv_path):
    altitudes, densities = [], []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            altitudes.append(float(row["altitude_km"]))
            densities.append(float(row["density_kg_m3"]))
    return np.array(altitudes), np.array(densities)


def train():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "atmosphere_data.csv")
    out_dir = os.path.join(base_dir, "saved_models")
    os.makedirs(out_dir, exist_ok=True)

    # Load and normalize
    altitudes, densities = load_data(csv_path)
    alt_max = 50.0  # must match tfjs_train.js
    X = torch.tensor(altitudes / alt_max, dtype=torch.float32).unsqueeze(1)
    Y = torch.tensor(densities, dtype=torch.float32).unsqueeze(1)

    # Train/val split (80/20)
    n = len(X)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    split = int(0.8 * n)
    X_train, Y_train = X[idx[:split]], Y[idx[:split]]
    X_val, Y_val = X[idx[split:]], Y[idx[split:]]

    # Train
    model = AtmosphereNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    print("\n  Training PyTorch model...")
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, Y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val), Y_val).item()
            print(f"    Epoch {epoch+1}: loss={loss.item():.6f}, val_loss={val_loss:.6f}")

    # Save model
    model_path = os.path.join(out_dir, "pytorch_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\n  Model saved -> {model_path}")

    # Generate predictions on same test inputs as TF.js
    model.eval()
    test_altitudes = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    test_norm = torch.tensor([a / alt_max for a in test_altitudes],
                             dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        preds = model(test_norm).squeeze().tolist()

    predictions = [{"altitude_km": a, "predicted_density": p}
                   for a, p in zip(test_altitudes, preds)]

    preds_path = os.path.join(out_dir, "pytorch_predictions.json")
    with open(preds_path, "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"  Predictions saved -> {preds_path}")


if __name__ == "__main__":
    train()

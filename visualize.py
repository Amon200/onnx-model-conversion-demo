"""
visualize.py — Generate plots for the ONNX interoperability demo

Produces:
  plots/01_atmosphere_data.png       — Raw training data scatter plot
  plots/02_model_predictions.png     — Both models' learned curves vs true data
  plots/03_cross_framework_error.png — Prediction errors across frameworks
  plots/04_weight_transfer_proof.png — TF.js vs PyTorch (loaded from TF.js weights)
"""

import json
import os
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, works without display
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
ALT_MAX = 50.0


def load_csv():
    alts, dens = [], []
    with open(os.path.join(BASE_DIR, "atmosphere_data.csv")) as f:
        reader = csv.DictReader(f)
        for row in reader:
            alts.append(float(row["altitude_km"]))
            dens.append(float(row["density_kg_m3"]))
    return np.array(alts), np.array(dens)


def load_predictions(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    alts = [d["altitude_km"] for d in data]
    preds = [d["predicted_density"] for d in data]
    return np.array(alts), np.array(preds)


def true_density(h_km):
    """Barometric formula (no noise) for reference curve."""
    return 1.225 * np.exp(-h_km / 8.5)


def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(labelsize=9)


def plot_01_data(alts, dens):
    """Scatter plot of raw training data with theoretical curve."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(alts, dens, s=8, alpha=0.5, c="#4A90D9", label="Training data (n=500)")

    h_smooth = np.linspace(0, 50, 200)
    ax.plot(h_smooth, true_density(h_smooth), "k--", linewidth=1.5,
            label=r"Theory: $\rho_0 \cdot e^{-h/H}$")

    style_ax(ax, "Atmospheric Density vs Altitude",
             "Altitude (km)", "Density (kg/m³)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_atmosphere_data.png"), dpi=150)
    plt.close(fig)
    print("  Saved 01_atmosphere_data.png")


def plot_02_predictions(alts, dens):
    """Both models' predictions overlaid on training data."""
    tfjs = load_predictions("tfjs_predictions.json")
    pytorch = load_predictions("pytorch_predictions.json")

    if tfjs is None and pytorch is None:
        print("  Skipping 02 — no prediction files found")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    # Training data (faded background)
    ax.scatter(alts, dens, s=6, alpha=0.2, c="gray", label="Training data")

    # Theoretical curve
    h_smooth = np.linspace(0, 50, 200)
    ax.plot(h_smooth, true_density(h_smooth), "k--", linewidth=1, alpha=0.4,
            label="Theoretical")

    # Model predictions
    if tfjs is not None:
        ax.plot(tfjs[0], tfjs[1], "o-", color="#E74C3C", markersize=6,
                linewidth=2, label="TF.js model")
    if pytorch is not None:
        ax.plot(pytorch[0], pytorch[1], "s--", color="#2ECC71", markersize=6,
                linewidth=2, label="PyTorch model")

    style_ax(ax, "Model Predictions: TF.js vs PyTorch",
             "Altitude (km)", "Predicted Density (kg/m³)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "02_model_predictions.png"), dpi=150)
    plt.close(fig)
    print("  Saved 02_model_predictions.png")


def plot_03_cross_framework_error():
    """Bar chart of prediction errors across framework boundaries."""
    tfjs = load_predictions("tfjs_predictions.json")
    pytorch = load_predictions("pytorch_predictions.json")

    if tfjs is None or pytorch is None:
        print("  Skipping 03 — need both prediction files")
        return

    # Compute errors at each test altitude
    alts = tfjs[0]
    tfjs_vs_pytorch = np.abs(tfjs[1] - pytorch[1])

    # Also compute error vs theoretical for both
    theoretical = true_density(alts)
    tfjs_vs_theory = np.abs(tfjs[1] - theoretical)
    pytorch_vs_theory = np.abs(pytorch[1] - theoretical)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: both models vs theory
    x = np.arange(len(alts))
    w = 0.35
    ax1.bar(x - w/2, tfjs_vs_theory, w, color="#E74C3C", alpha=0.8, label="TF.js vs Theory")
    ax1.bar(x + w/2, pytorch_vs_theory, w, color="#2ECC71", alpha=0.8, label="PyTorch vs Theory")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(a)}" for a in alts], fontsize=8)
    style_ax(ax1, "Model Error vs Theoretical Curve",
             "Altitude (km)", "Absolute Error (kg/m³)")
    ax1.legend(fontsize=9)

    # Right: TF.js vs PyTorch (shows both learned similar functions)
    ax2.bar(x, tfjs_vs_pytorch, 0.5, color="#3498DB", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(a)}" for a in alts], fontsize=8)
    style_ax(ax2, "TF.js vs PyTorch Prediction Difference",
             "Altitude (km)", "Absolute Difference (kg/m³)")

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "03_cross_framework_error.png"), dpi=150)
    plt.close(fig)
    print("  Saved 03_cross_framework_error.png")


def plot_04_weight_transfer():
    """
    Proves Direction 1 works: TF.js predictions vs PyTorch loaded with TF.js weights.
    Errors should be < 1e-5 (float32 precision only).
    """
    tfjs = load_predictions("tfjs_predictions.json")
    if tfjs is None:
        print("  Skipping 04 — no TF.js predictions found")
        return

    # Load the PyTorch model with TF.js weights and recompute
    try:
        import torch
        from pytorch_train import AtmosphereNet

        weights_path = os.path.join(MODELS_DIR, "tfjs_as_pytorch.pth")
        if not os.path.exists(weights_path):
            print("  Skipping 04 — tfjs_as_pytorch.pth not found")
            return

        model = AtmosphereNet()
        model.load_state_dict(torch.load(weights_path, weights_only=True))
        model.eval()

        test_input = torch.tensor([[a / ALT_MAX] for a in tfjs[0]], dtype=torch.float32)
        with torch.no_grad():
            pt_preds = model(test_input).squeeze().numpy()
    except Exception as e:
        print(f"  Skipping 04 — error loading model: {e}")
        return

    errors = np.abs(tfjs[1] - pt_preds)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[3, 1])

    # Top: overlaid predictions (should be nearly identical)
    ax1.plot(tfjs[0], tfjs[1], "o-", color="#E74C3C", markersize=7,
             linewidth=2, label="TF.js (original)")
    ax1.plot(tfjs[0], pt_preds, "x--", color="#2ECC71", markersize=9,
             linewidth=2, markeredgewidth=2, label="PyTorch (TF.js weights)")
    style_ax(ax1, "Weight Transfer Proof: TF.js → PyTorch",
             "", "Predicted Density (kg/m³)")
    ax1.legend(fontsize=10)

    # Bottom: error magnitude
    ax2.bar(range(len(errors)), errors, color="#9B59B6", alpha=0.8)
    ax2.set_xticks(range(len(tfjs[0])))
    ax2.set_xticklabels([f"{int(a)} km" for a in tfjs[0]], fontsize=8)
    ax2.set_ylabel("Abs Error", fontsize=10)
    ax2.set_xlabel("Test Altitude", fontsize=10)
    ax2.ticklabel_format(axis="y", style="scientific", scilimits=(-8, -6))
    ax2.set_title(f"Transfer Error (max: {max(errors):.2e})", fontsize=11, pad=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "04_weight_transfer_proof.png"), dpi=150)
    plt.close(fig)
    print("  Saved 04_weight_transfer_proof.png")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 60 + "\n")

    alts, dens = load_csv()

    plot_01_data(alts, dens)
    plot_02_predictions(alts, dens)
    plot_03_cross_framework_error()
    plot_04_weight_transfer()

    print(f"\n  All plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()

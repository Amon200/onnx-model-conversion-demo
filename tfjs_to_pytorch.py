"""
tfjs_to_pytorch.py — Direction 1: TensorFlow.js -> PyTorch (via weight transfer)

How it works:
  1. Reads saved_models/tfjs_weights.json (plain JSON exported by tfjs_train.js)
  2. Loads weights directly into a PyTorch model (same architecture)
  3. Exports the loaded model to ONNX format
  4. Validates predictions match the original TF.js predictions

Weight Convention:
  TF.js Dense kernel shape: [in_features, out_features]  (row-major)
  PyTorch Linear weight shape: [out_features, in_features] (transposed)
  Biases: same shape [out_features] in both — no transpose needed

This approach bypasses tensorflowjs_converter and tf2onnx entirely,
which eliminates the TensorFlow Python dependency for this direction.
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn

# Import the same model class
from pytorch_train import AtmosphereNet


def load_tfjs_weights(json_path):
    """Load weight arrays from the JSON file exported by tfjs_train.js."""
    with open(json_path, "r") as f:
        layers = json.load(f)
    print(f"  Loaded {len(layers)} layer weight sets from {json_path}")
    for i, layer in enumerate(layers):
        k = np.array(layer["kernel"])
        b = np.array(layer["bias"])
        print(f"    Layer {i} ({layer['name']}): kernel={k.shape}, bias={b.shape}")
    return layers


def transfer_weights(model, tfjs_layers):
    """
    Copy TF.js weights into PyTorch model.

    The key insight: TF.js stores Dense kernels as [in, out],
    but PyTorch Linear stores weights as [out, in].
    So we transpose each kernel before loading.
    """
    pytorch_layers = [model.fc1, model.fc2, model.fc3]

    if len(tfjs_layers) != len(pytorch_layers):
        raise ValueError(
            f"Layer count mismatch: TF.js has {len(tfjs_layers)}, "
            f"PyTorch has {len(pytorch_layers)}"
        )

    for i, (tfjs_layer, pt_layer) in enumerate(zip(tfjs_layers, pytorch_layers)):
        kernel = np.array(tfjs_layer["kernel"])  # shape [in, out]
        bias = np.array(tfjs_layer["bias"])       # shape [out]

        # Transpose: TF [in, out] -> PyTorch [out, in]
        weight_tensor = torch.tensor(kernel.T, dtype=torch.float32)
        bias_tensor = torch.tensor(bias, dtype=torch.float32)

        # Verify shapes match
        expected_w = pt_layer.weight.shape
        expected_b = pt_layer.bias.shape
        if weight_tensor.shape != expected_w:
            raise ValueError(
                f"Layer {i}: weight shape {weight_tensor.shape} != expected {expected_w}"
            )
        if bias_tensor.shape != expected_b:
            raise ValueError(
                f"Layer {i}: bias shape {bias_tensor.shape} != expected {expected_b}"
            )

        pt_layer.weight.data = weight_tensor
        pt_layer.bias.data = bias_tensor
        print(f"    Layer {i}: transferred weight {weight_tensor.shape}, bias {bias_tensor.shape}")


def export_to_onnx(model, onnx_path):
    """Export PyTorch model to ONNX format using tracing."""
    model.eval()
    dummy_input = torch.randn(1, 1)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["altitude_normalized"],
        output_names=["density_prediction"],
        dynamic_axes={
            "altitude_normalized": {0: "batch_size"},
            "density_prediction": {0: "batch_size"},
        },
        opset_version=13,
    )
    print(f"  Exported ONNX -> {onnx_path}")


def validate_against_tfjs(model, predictions_path):
    """Compare PyTorch predictions against original TF.js predictions."""
    with open(predictions_path, "r") as f:
        tfjs_preds = json.load(f)

    model.eval()
    alt_max = 50.0

    print("\n  Validation: TF.js original vs PyTorch (loaded from TF.js weights)")
    print(f"  {'Alt(km)':>8} {'TF.js':>12} {'PyTorch':>12} {'Abs Error':>12}")
    print(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*12}")

    errors = []
    for entry in tfjs_preds:
        alt = entry["altitude_km"]
        tfjs_val = entry["predicted_density"]

        inp = torch.tensor([[alt / alt_max]], dtype=torch.float32)
        with torch.no_grad():
            pt_val = model(inp).item()

        err = abs(tfjs_val - pt_val)
        errors.append(err)
        print(f"  {alt:8.1f} {tfjs_val:12.6f} {pt_val:12.6f} {err:12.8f}")

    max_err = max(errors)
    mean_err = sum(errors) / len(errors)
    print(f"\n  Max absolute error:  {max_err:.10f}")
    print(f"  Mean absolute error: {mean_err:.10f}")

    # Float32 precision across JS/Python should be < 1e-5
    if max_err < 1e-4:
        print("  ✓ PASS — Predictions match within tolerance")
    else:
        print("  ⚠ WARNING — Errors larger than expected (may indicate weight mismatch)")

    return max_err


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "saved_models")

    weights_path = os.path.join(models_dir, "tfjs_weights.json")
    tfjs_preds_path = os.path.join(models_dir, "tfjs_predictions.json")
    onnx_path = os.path.join(models_dir, "tfjs_converted.onnx")
    pt_path = os.path.join(models_dir, "tfjs_as_pytorch.pth")

    if not os.path.exists(weights_path):
        print(f"  ERROR: {weights_path} not found. Run 'node tfjs_train.js' first.")
        return

    print("\n" + "=" * 60)
    print("  DIRECTION 1: TensorFlow.js -> PyTorch -> ONNX")
    print("=" * 60)

    # Step 1: Load TF.js weights
    print("\n  Step 1: Load TF.js weights from JSON")
    tfjs_layers = load_tfjs_weights(weights_path)

    # Step 2: Create PyTorch model and transfer weights
    print("\n  Step 2: Transfer weights to PyTorch model")
    model = AtmosphereNet()
    transfer_weights(model, tfjs_layers)

    # Step 3: Save PyTorch model
    torch.save(model.state_dict(), pt_path)
    print(f"\n  PyTorch model saved -> {pt_path}")

    # Step 4: Export to ONNX
    print("\n  Step 3: Export to ONNX")
    export_to_onnx(model, onnx_path)

    # Step 5: Validate
    print("\n  Step 4: Validate predictions")
    validate_against_tfjs(model, tfjs_preds_path)


if __name__ == "__main__":
    main()

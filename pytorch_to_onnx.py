"""
pytorch_to_onnx.py — Direction 2: PyTorch -> ONNX

How it works:
  1. Loads the PyTorch-trained model (pytorch_model.pth)
  2. Exports to ONNX using torch.onnx.export (tracing)
  3. Validates ONNX output matches PyTorch using onnxruntime (Python)

The ONNX file is then loaded in Node.js by validate_onnx_node.js
to prove cross-language inference works.
"""

import json
import os
import numpy as np
import torch
import onnxruntime as ort

from pytorch_train import AtmosphereNet


def export_to_onnx(model, onnx_path):
    """Export PyTorch model to ONNX using tracing."""
    model.eval()
    dummy = torch.randn(1, 1)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["altitude_normalized"],
        output_names=["density_prediction"],
        dynamic_axes={
            "altitude_normalized": {0: "batch_size"},
            "density_prediction": {0: "batch_size"},
        },
        opset_version=13,
    )
    print(f"  Exported -> {onnx_path}")


def validate_onnx_vs_pytorch(model, onnx_path):
    """Run same inputs through PyTorch and ONNX Runtime, compare outputs."""
    model.eval()
    alt_max = 50.0
    test_altitudes = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    # PyTorch predictions
    test_input = torch.tensor([[a / alt_max] for a in test_altitudes],
                              dtype=torch.float32)
    with torch.no_grad():
        pt_preds = model(test_input).squeeze().numpy()

    # ONNX Runtime predictions
    session = ort.InferenceSession(onnx_path)
    ort_input = {session.get_inputs()[0].name: test_input.numpy()}
    ort_preds = session.run(None, ort_input)[0].squeeze()

    print("\n  Validation: PyTorch vs ONNX Runtime (Python)")
    print(f"  {'Alt(km)':>8} {'PyTorch':>12} {'ONNX-RT':>12} {'Abs Error':>12}")
    print(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*12}")

    errors = []
    for i, alt in enumerate(test_altitudes):
        err = abs(float(pt_preds[i]) - float(ort_preds[i]))
        errors.append(err)
        print(f"  {alt:8.1f} {pt_preds[i]:12.6f} {ort_preds[i]:12.6f} {err:12.10f}")

    max_err = max(errors)
    print(f"\n  Max absolute error: {max_err:.12f}")

    # PyTorch -> ONNX export is near-lossless (same float32 ops)
    if max_err < 1e-6:
        print("  ✓ PASS — ONNX export is numerically identical")
    else:
        print("  ⚠ WARNING — Unexpected divergence")

    return max_err


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "saved_models")

    pt_path = os.path.join(models_dir, "pytorch_model.pth")
    onnx_path = os.path.join(models_dir, "pytorch_exported.onnx")

    if not os.path.exists(pt_path):
        print(f"  ERROR: {pt_path} not found. Run 'python pytorch_train.py' first.")
        return

    print("\n" + "=" * 60)
    print("  DIRECTION 2: PyTorch -> ONNX")
    print("=" * 60)

    # Load trained PyTorch model
    model = AtmosphereNet()
    model.load_state_dict(torch.load(pt_path, weights_only=True))
    model.eval()
    print(f"\n  Loaded PyTorch model from {pt_path}")

    # Export
    print("\n  Step 1: Export PyTorch -> ONNX")
    export_to_onnx(model, onnx_path)

    # Validate
    print("\n  Step 2: Validate ONNX matches PyTorch")
    validate_onnx_vs_pytorch(model, onnx_path)

    print(f"\n  Next: Run 'node validate_onnx_node.js' to load this ONNX in JavaScript!")


if __name__ == "__main__":
    main()

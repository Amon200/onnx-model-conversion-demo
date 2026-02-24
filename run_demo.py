"""
run_demo.py — Orchestrates the full ONNX interoperability demo

Steps:
  1. Generate synthetic atmosphere data
  2. Train TF.js model in Node.js
  3. Train PyTorch model in Python
  4. Direction 1: TF.js weights -> PyTorch -> ONNX
  5. Direction 2: PyTorch -> ONNX
  6. Cross-validate everything in Node.js
"""

import subprocess
import sys
import os
import shutil


def run(cmd, label, shell=False):
    """Run a command, print output, return success/failure."""
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"{'─' * 60}\n")
    try:
        result = subprocess.run(
            cmd, shell=shell, check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n  ✗ FAILED: {e}")
        return False
    except FileNotFoundError as e:
        print(f"\n  ✗ NOT FOUND: {e}")
        return False


def check_deps():
    """Quick dependency check."""
    print("=" * 60)
    print("  ONNX INTEROPERABILITY DEMO (Simplified)")
    print("  TensorFlow.js (JS) <-> ONNX <-> PyTorch (Python)")
    print("=" * 60)

    ok = True

    # Python packages
    print("\n  Python dependencies:")
    for pkg, imp in [("torch", "torch"), ("onnx", "onnx"),
                     ("onnxruntime", "onnxruntime"), ("numpy", "numpy")]:
        try:
            mod = __import__(imp)
            ver = getattr(mod, "__version__", "?")
            print(f"    ✓ {pkg} ({ver})")
        except ImportError:
            print(f"    ✗ {pkg} — MISSING")
            ok = False

    # Node.js
    print("\n  Node.js dependencies:")
    node = shutil.which("node")
    if node:
        result = subprocess.run(["node", "--version"], capture_output=True, text=True)
        print(f"    ✓ Node.js {result.stdout.strip()}")
    else:
        print("    ✗ Node.js — NOT FOUND")
        ok = False

    nm = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_modules")
    if os.path.isdir(nm):
        print(f"    ✓ node_modules/ present")
    else:
        print(f"    ✗ node_modules/ missing — run 'npm install'")
        ok = False

    if not ok:
        print("\n  ⚠ Missing dependencies. Install them first.")
        resp = input("  Continue anyway? [y/N]: ").strip().lower()
        if resp != "y":
            sys.exit(1)

    return ok


def main():
    check_deps()
    py = sys.executable

    # Step 1: Generate data
    if not run([py, "generate_data.py"], "Step 1/7: Generate atmosphere data"):
        print("  FATAL: Data generation failed.")
        return

    # Step 2: Train TF.js model
    if not run(["node", "tfjs_train.js"], "Step 2/7: Train TF.js model (Node.js)"):
        print("  FATAL: TF.js training failed.")
        return

    # Step 3: Train PyTorch model
    if not run([py, "pytorch_train.py"], "Step 3/7: Train PyTorch model"):
        print("  FATAL: PyTorch training failed.")
        return

    # Step 4: TF.js -> PyTorch -> ONNX
    if not run([py, "tfjs_to_pytorch.py"], "Step 4/7: Direction 1 — TF.js -> PyTorch -> ONNX"):
        print("  WARNING: Direction 1 failed, continuing...")

    # Step 5: PyTorch -> ONNX
    if not run([py, "pytorch_to_onnx.py"], "Step 5/7: Direction 2 — PyTorch -> ONNX"):
        print("  WARNING: Direction 2 failed, continuing...")

    # Step 6: Cross-validate in Node.js
    run(["node", "validate_onnx_node.js"], "Step 6/7: Cross-language validation (Node.js)")

    # Step 7: Visualize
    run([py, "visualize.py"], "Step 7/7: Generate visualizations")

    print("\n" + "=" * 60)
    print("  ALL STEPS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

/**
 * validate_onnx_node.js — Load ONNX models in Node.js via onnxruntime-node
 *
 * This proves the full round-trip:
 *   1. Loads tfjs_converted.onnx  (TF.js -> PyTorch -> ONNX)
 *   2. Loads pytorch_exported.onnx (PyTorch -> ONNX)
 *   3. Runs inference on both and compares with original predictions
 *
 * ONNX Runtime uses the same C++ core in both Python and Node.js,
 * so results should be numerically identical regardless of language.
 */

const ort = require("onnxruntime-node");
const fs = require("fs");
const path = require("path");

const ALT_MAX = 50.0;
const TEST_ALTITUDES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50];

async function runOnnxInference(onnxPath, label) {
  console.log(`\n  Loading: ${label}`);
  console.log(`  File: ${onnxPath}`);

  const session = await ort.InferenceSession.create(onnxPath);

  // Build input tensor
  const inputData = new Float32Array(TEST_ALTITUDES.map((a) => a / ALT_MAX));
  const inputTensor = new ort.Tensor("float32", inputData, [TEST_ALTITUDES.length, 1]);

  // Get the input name from the model
  const inputName = session.inputNames[0];
  const results = await session.run({ [inputName]: inputTensor });

  // Get output
  const outputName = session.outputNames[0];
  const output = results[outputName].data;

  const predictions = TEST_ALTITUDES.map((alt, i) => ({
    altitude_km: alt,
    predicted_density: output[i],
  }));

  return predictions;
}

function comparePredictions(predsA, predsB, labelA, labelB) {
  console.log(`\n  Comparison: ${labelA} vs ${labelB}`);
  console.log(
    `  ${"Alt(km)".padStart(8)} ${labelA.padStart(12)} ${labelB.padStart(12)} ${"Abs Error".padStart(12)}`
  );
  console.log(`  ${"-".repeat(8)} ${"-".repeat(12)} ${"-".repeat(12)} ${"-".repeat(12)}`);

  let maxErr = 0;
  for (let i = 0; i < predsA.length; i++) {
    const a = predsA[i].predicted_density;
    const b = predsB[i].predicted_density;
    const err = Math.abs(a - b);
    maxErr = Math.max(maxErr, err);
    console.log(
      `  ${predsA[i].altitude_km.toString().padStart(8)} ${a.toFixed(6).padStart(12)} ${b.toFixed(6).padStart(12)} ${err.toFixed(8).padStart(12)}`
    );
  }

  console.log(`\n  Max error: ${maxErr.toExponential(4)}`);
  if (maxErr < 1e-4) {
    console.log("  ✓ PASS");
  } else {
    console.log("  ⚠ Divergence detected");
  }
  return maxErr;
}

async function main() {
  const modelsDir = path.join(__dirname, "saved_models");

  console.log("=" .repeat(60));
  console.log("  CROSS-LANGUAGE VALIDATION (Node.js / ONNX Runtime)");
  console.log("=".repeat(60));

  // Load original predictions from both frameworks
  const tfjsPredsPath = path.join(modelsDir, "tfjs_predictions.json");
  const pytorchPredsPath = path.join(modelsDir, "pytorch_predictions.json");

  // ── Validate Direction 1: TF.js -> ONNX (via PyTorch export) ──
  const tfjsOnnxPath = path.join(modelsDir, "tfjs_converted.onnx");
  if (fs.existsSync(tfjsOnnxPath)) {
    const onnxPreds = await runOnnxInference(tfjsOnnxPath, "TF.js-origin ONNX");

    if (fs.existsSync(tfjsPredsPath)) {
      const tfjsOriginal = JSON.parse(fs.readFileSync(tfjsPredsPath, "utf-8"));
      comparePredictions(tfjsOriginal, onnxPreds, "TF.js-orig", "ONNX-node");
    }
  } else {
    console.log(`\n  Skipping Direction 1: ${tfjsOnnxPath} not found`);
    console.log("  Run 'python tfjs_to_pytorch.py' first");
  }

  // ── Validate Direction 2: PyTorch -> ONNX ──
  const ptOnnxPath = path.join(modelsDir, "pytorch_exported.onnx");
  if (fs.existsSync(ptOnnxPath)) {
    const onnxPreds = await runOnnxInference(ptOnnxPath, "PyTorch-origin ONNX");

    if (fs.existsSync(pytorchPredsPath)) {
      const ptOriginal = JSON.parse(fs.readFileSync(pytorchPredsPath, "utf-8"));
      comparePredictions(ptOriginal, onnxPreds, "PyTorch-orig", "ONNX-node");
    }
  } else {
    console.log(`\n  Skipping Direction 2: ${ptOnnxPath} not found`);
    console.log("  Run 'python pytorch_to_onnx.py' first");
  }

  console.log("\n" + "=".repeat(60));
  console.log("  DONE — Cross-language validation complete");
  console.log("=".repeat(60));
}

main().catch(console.error);

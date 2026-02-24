/**
 * tfjs_train.js — Train a small regression model in TensorFlow.js (Node.js)
 *
 * Uses pure-JS @tensorflow/tfjs (no native C++ bindings), so it runs on
 * any Node.js version without needing node-gyp or pre-built binaries.
 * Training is CPU-only JS, but fast enough for this small model/dataset.
 *
 * Architecture: Input(1) -> Dense(32,relu) -> Dense(16,relu) -> Dense(1)
 * Task: Predict atmospheric density from altitude
 *
 * Outputs:
 *   saved_models/tfjs_weights.json   — weights as plain arrays (portable)
 *   saved_models/tfjs_predictions.json — predictions on test inputs
 */

const tf = require("@tensorflow/tfjs");
const fs = require("fs");
const path = require("path");

async function main() {
  console.log("  TF.js version:", tf.version.tfjs);

  // ── Load CSV ──
  const csvPath = path.join(__dirname, "atmosphere_data.csv");
  const raw = fs.readFileSync(csvPath, "utf-8").trim().split("\n").slice(1);
  const altitudes = [];
  const densities = [];
  for (const line of raw) {
    const [a, d] = line.split(",").map(Number);
    altitudes.push(a);
    densities.push(d);
  }

  // ── Normalize inputs to [0,1] ──
  const altMax = 50.0; // known max altitude in km
  const altNorm = altitudes.map((a) => a / altMax);

  const xs = tf.tensor2d(altNorm, [altNorm.length, 1]);
  const ys = tf.tensor2d(densities, [densities.length, 1]);

  // ── Build model ──
  // IMPORTANT: This exact architecture must be replicated in PyTorch
  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [1], units: 32, activation: "relu" }));
  model.add(tf.layers.dense({ units: 16, activation: "relu" }));
  model.add(tf.layers.dense({ units: 1 }));

  model.compile({ optimizer: tf.train.adam(0.01), loss: "meanSquaredError" });
  model.summary();

  // ── Train ──
  console.log("\n  Training...");
  await model.fit(xs, ys, {
    epochs: 200,
    batchSize: 32,
    validationSplit: 0.2,
    verbose: 0,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        if ((epoch + 1) % 50 === 0) {
          console.log(
            `    Epoch ${epoch + 1}: loss=${logs.loss.toFixed(6)}, val_loss=${logs.val_loss.toFixed(6)}`
          );
        }
      },
    },
  });

  // ── Export weights as plain JSON ──
  // This avoids needing tensorflowjs_converter entirely.
  // Each layer's kernel (weight matrix) and bias are stored as nested arrays.
  const outDir = path.join(__dirname, "saved_models");
  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  const weightData = [];
  for (const layer of model.layers) {
    const ws = layer.getWeights();
    if (ws.length === 0) continue; // skip input layer if any
    const kernel = ws[0].arraySync(); // 2D array [in, out]
    const bias = ws[1].arraySync(); // 1D array [out]
    weightData.push({
      name: layer.name,
      kernel: kernel,
      bias: bias,
    });
  }

  const weightsPath = path.join(outDir, "tfjs_weights.json");
  fs.writeFileSync(weightsPath, JSON.stringify(weightData, null, 2));
  console.log(`\n  Weights saved -> ${weightsPath}`);

  // ── Generate predictions on standardized test inputs ──
  const testAltitudes = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50];
  const testNorm = testAltitudes.map((a) => a / altMax);
  const testTensor = tf.tensor2d(testNorm, [testNorm.length, 1]);
  const preds = model.predict(testTensor).arraySync().flat();

  const predictions = testAltitudes.map((alt, i) => ({
    altitude_km: alt,
    predicted_density: preds[i],
  }));

  const predsPath = path.join(outDir, "tfjs_predictions.json");
  fs.writeFileSync(predsPath, JSON.stringify(predictions, null, 2));
  console.log(`  Predictions saved -> ${predsPath}`);

  // ── Also save normalization info for Python side ──
  const metaPath = path.join(outDir, "model_meta.json");
  fs.writeFileSync(
    metaPath,
    JSON.stringify({
      architecture: [1, 32, 16, 1],
      activations: ["relu", "relu", "linear"],
      input_normalization: { method: "divide_by_max", max_value: altMax },
    }, null, 2)
  );
  console.log(`  Metadata saved -> ${metaPath}`);
}

main().catch(console.error);

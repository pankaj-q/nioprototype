/**
 * Learns the difficulty formula's weights from data/difficulty-dataset.csv and writes
 * model/difficulty-model.json. Rerun whenever the dataset changes.
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { Dataset } from "./src/dataset";
import { Difficulty, type DifficultyModel, type Evaluation } from "./src/difficulty";
import { loadCalibrationTokenCount, type TokenCounter } from "./src/token-counter";

const DATASET = join(import.meta.dir, "data", "difficulty-dataset.csv");
const MODEL_DIR = join(import.meta.dir, "model");

const rows = Dataset.parse(await Bun.file(DATASET).text());
if (rows.isErr()) {
  console.error(`Could not read ${DATASET}: ${rows.error.message}`);
  process.exit(1);
}

const calibrationCount = await loadCalibrationTokenCount();
if (calibrationCount.isErr()) {
  console.error(calibrationCount.error.message);
  process.exit(1);
}

// Each prompt is tokenized by six models; cache so fitting and scoring reuse the counts.
const cache = new Map<string, number>();
const count: TokenCounter = (text) => {
  const hit = cache.get(text);
  if (hit !== undefined) return hit;
  const n = calibrationCount.value(text);
  cache.set(text, n);
  return n;
};

// Every 5th prompt is held out: the formula is fitted without it, then scored on it.
const test = rows.value.filter((r) => r.id % 5 === 0);
const trainRows = rows.value.filter((r) => r.id % 5 !== 0);

const heldOut = Difficulty.train(trainRows, count);
if (heldOut.isErr()) {
  console.error(heldOut.error.message);
  process.exit(1);
}
const holdout = Difficulty.evaluate(heldOut.value, test, count);

const full = Difficulty.train(rows.value, count);
if (full.isErr()) {
  console.error(full.error.message);
  process.exit(1);
}
const model: DifficultyModel = { version: 1, ...full.value, holdout };
await mkdir(MODEL_DIR, { recursive: true });
await Bun.write(join(MODEL_DIR, "difficulty-model.json"), JSON.stringify(model));

const fmt = (e: Evaluation) => ({
  rows: e.rows,
  "R²": e.r2.toFixed(3),
  MAE: e.mae.toFixed(3),
  RMSE: e.rmse.toFixed(3),
  "type accuracy": `${(e.typeAccuracy * 100).toFixed(1)}%`,
  "tier accuracy": `${(e.tierAccuracy * 100).toFixed(1)}%`,
});

const { weights, tiers } = model;
console.log(`Fitted on ${rows.value.length} prompts.\n`);
console.log("difficulty = Σ P(type|prompt)·base(type) + wₜ·(ln(1+tokens) − T̄) + wₙ·(ln(1+numbers) − N̄)\n");
console.log(`  wₜ (tokens)  = ${weights.tokens.toFixed(4)}    T̄ = ${weights.center.logTokens.toFixed(4)}`);
console.log(`  wₙ (numbers) = ${weights.numbers.toFixed(4)}    N̄ = ${weights.center.logNumbers.toFixed(4)}\n`);
console.table(
  Object.entries(weights.base)
    .sort((a, b) => a[1] - b[1])
    .map(([type, base]) => ({ type, base: Number(base.toFixed(4)) })),
);
console.log(`Tiers: easy < ${tiers.mediumFrom.toFixed(2)} ≤ medium < ${tiers.hardFrom.toFixed(2)} ≤ hard\n`);
console.log("Accuracy");
console.table({
  "held-out 20% (never seen)": fmt(holdout),
  "all rows (in-sample)": fmt(Difficulty.evaluate(model, rows.value, count)),
});
console.log(`Wrote ${join(MODEL_DIR, "difficulty-model.json")}`);

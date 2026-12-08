/**
 * Recomputes every prompt's difficulty with the formula and writes
 * data/difficulty-recomputed.csv. Each value is exactly what `bun run difficulty`
 * prints for that prompt, rounded to 2 decimals. The original label is kept beside it.
 */
import { join } from "node:path";
import { Dataset } from "./src/dataset";
import { Difficulty } from "./src/difficulty";
import { loadCalibrationTokenCount } from "./src/token-counter";

const DATASET = join(import.meta.dir, "data", "difficulty-dataset.csv");
const MODEL = join(import.meta.dir, "model", "difficulty-model.json");
const OUT = join(import.meta.dir, "data", "difficulty-recomputed.csv");

const rows = Dataset.parse(await Bun.file(DATASET).text());
if (rows.isErr()) {
  console.error(`Could not read ${DATASET}: ${rows.error.message}`);
  process.exit(1);
}
const model = Difficulty.parse(await Bun.file(MODEL).json());
if (model.isErr()) {
  console.error(model.error.message);
  process.exit(1);
}
const count = await loadCalibrationTokenCount();
if (count.isErr()) {
  console.error(count.error.message);
  process.exit(1);
}

const cell = (s: string) => (/[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s);
const lines = ["id,prompt,type,original_difficulty,difficulty,tier"];
for (const r of rows.value) {
  const b = Difficulty.score(model.value, r.prompt, count.value);
  lines.push([r.id, cell(r.prompt), r.type, r.difficulty, b.difficulty.toFixed(2), b.tier].join(","));
}
await Bun.write(OUT, `${lines.join("\n")}\n`);
console.log(`Wrote ${rows.value.length} recomputed difficulties to ${OUT}`);

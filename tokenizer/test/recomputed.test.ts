import { describe, expect, test } from "bun:test";
import { join } from "node:path";
import { Dataset } from "../src/dataset";
import { Difficulty } from "../src/difficulty";
import { loadCalibrationTokenCount } from "../src/token-counter";

// Every difficulty in data/difficulty-recomputed.csv must be exactly what the formula gives.
describe("recomputed dataset", async () => {
  const root = join(import.meta.dir, "..");
  const model = Difficulty.parse(await Bun.file(join(root, "model", "difficulty-model.json")).json());
  if (model.isErr()) throw model.error;
  const count = await loadCalibrationTokenCount();
  if (count.isErr()) throw count.error;
  const [, ...rows] = Dataset.parseCsv(await Bun.file(join(root, "data", "difficulty-recomputed.csv")).text());

  test("has a row for every prompt", () => {
    expect(rows.length).toBe(2750);
  });

  test("each stored difficulty matches the formula", () => {
    const mismatches = rows.filter(([, prompt = "", , , stored]) => {
      const b = Difficulty.score(model.value, prompt, count.value);
      return b.difficulty.toFixed(2) !== stored;
    });
    expect(mismatches).toEqual([]);
  });
});

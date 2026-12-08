/**
 * Scores a prompt's difficulty and shows every step of the formula.
 *
 *   bun difficulty.ts "What is the derivative of x^3 * sin(x)?"
 *   echo "prompt" | bun difficulty.ts
 */
import { join } from "node:path";
import { Difficulty } from "./src/difficulty";
import { loadCalibrationTokenCount } from "./src/token-counter";

const MODEL = join(import.meta.dir, "model", "difficulty-model.json");

const prompt = (process.argv.slice(2).join(" ") || (await Bun.stdin.text())).trim();
if (!prompt) {
  console.error('Give a prompt: bun difficulty.ts "your prompt", or pipe it on stdin.');
  process.exit(1);
}

const file = Bun.file(MODEL);
if (!(await file.exists())) {
  console.error(`No trained model at ${MODEL}. Run \`bun run calibrate\` first.`);
  process.exit(1);
}
const model = Difficulty.parse(await file.json());
if (model.isErr()) {
  console.error(model.error.message);
  process.exit(1);
}
const count = await loadCalibrationTokenCount();
if (count.isErr()) {
  console.error(count.error.message);
  process.exit(1);
}

const { weights, tiers, holdout } = model.value;
const b = Difficulty.score(model.value, prompt, count.value);
const f = (n: number, d = 3) => (n >= 0 ? " " : "") + n.toFixed(d);
const pct = (p: number) => `${(p * 100).toFixed(1)}%`;

console.log(`\nPrompt  ${prompt.length > 100 ? `${prompt.slice(0, 100)}…` : prompt}\n`);

console.log("1. Task type  (Naive Bayes over the prompt's words)");
const shown = b.types.filter((t, i) => i < 3 || t.p >= 0.05);
for (const t of shown) {
  console.log(`   ${t.type.padEnd(12)} P=${pct(t.p).padStart(6)}   base ${f(weights.base[t.type] ?? 0)}`);
}
console.log(`   type term = Σ P·base = ${f(b.terms.type)}\n`);

console.log("2. Length  (calibrated mean token count)");
console.log(
  `   T = ${b.tokens.toFixed(1)}   term = ${weights.tokens.toFixed(3)} × (ln(1+${b.tokens.toFixed(1)}) − ${weights.center.logTokens.toFixed(3)}) = ${f(b.terms.tokens)}\n`,
);

console.log("3. Numbers to work with");
console.log(
  `   N = ${b.numbers}   term = ${weights.numbers.toFixed(3)} × (ln(1+${b.numbers}) − ${weights.center.logNumbers.toFixed(3)}) = ${f(b.terms.numbers)}\n`,
);

console.log(
  `Difficulty = ${f(b.terms.type)} ${b.terms.tokens < 0 ? "−" : "+"} ${Math.abs(b.terms.tokens).toFixed(3)} ${b.terms.numbers < 0 ? "−" : "+"} ${Math.abs(b.terms.numbers).toFixed(3)} = ${b.difficulty.toFixed(2)}`,
);
console.log(`   harder than ${b.percentile.toFixed(0)}% of the dataset → ${b.tier.toUpperCase()}`);
console.log(
  `   (easy < ${tiers.mediumFrom.toFixed(2)} ≤ medium < ${tiers.hardFrom.toFixed(2)} ≤ hard; 0 is the average prompt, 1 is one std dev harder)`,
);
console.log(
  `\nOn ${holdout.rows} held-out prompts: R² ${holdout.r2.toFixed(3)}, mean error ±${holdout.mae.toFixed(2)}, tier right ${pct(holdout.tierAccuracy)}.`,
);

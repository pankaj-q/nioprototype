import { Result, TaggedError } from "better-result";
import type { DatasetRow } from "./dataset";
import { leastSquares, type SingularFitError } from "./least-squares";
import { NaiveBayes, type TypeProbability } from "./naive-bayes";
import type { TokenCounter } from "./token-counter";

/**
 * Prompt difficulty, on the same scale as the dataset's `difficulty` column
 * (a z-score: 0 is the average prompt, +1 is one standard deviation harder).
 *
 *   difficulty = Σₖ P(typeₖ | prompt) · baseₖ  +  wₜ · (ln(1 + T) − T̄)  +  wₙ · (ln(1 + N) − N̄)
 *
 *   P(typeₖ | prompt)  Naive Bayes guess of the task type (math, code, translation, ...)
 *   baseₖ              difficulty of a typical-length prompt of that type
 *   T                  prompt length in tokens, averaged over the six models' tokenizers
 *   N                  how many numbers the prompt contains (each one is a value to carry)
 *   T̄, N̄               dataset averages of ln(1 + T) and ln(1 + N)
 *
 * baseₖ, wₜ and wₙ are fitted by least squares against the labelled dataset.
 * Logs, because going from 5 to 50 tokens matters far more than going from 500 to 545.
 */
export type Tier = "easy" | "medium" | "hard";

export type DifficultyWeights = {
  /** Difficulty of a prompt of this type with typical length and number count. */
  base: Record<string, number>;
  tokens: number;
  numbers: number;
  /** Training means of ln(1+T) and ln(1+N); features are measured from these. */
  center: { logTokens: number; logNumbers: number };
};

export type Evaluation = {
  rows: number;
  /** Share of the variance in the labels the formula explains. 1 is perfect. */
  r2: number;
  mae: number;
  rmse: number;
  /** Share of prompts whose most likely type matches the label. */
  typeAccuracy: number;
  /** Share of prompts whose tier matches the tier of the labelled difficulty. */
  tierAccuracy: number;
};

export type DifficultyModel = {
  version: 1;
  classifier: NaiveBayes;
  weights: DifficultyWeights;
  /** Difficulty at every percentile 0..100 of the training labels. */
  quantiles: number[];
  /** Tier edges: the 33rd and 67th percentile of the training labels. */
  tiers: { mediumFrom: number; hardFrom: number };
  /** Trained on 80% of rows, scored on the other 20% it never saw. */
  holdout: Evaluation;
};

export type Breakdown = {
  types: TypeProbability[];
  tokens: number;
  numbers: number;
  terms: { type: number; tokens: number; numbers: number };
  difficulty: number;
  percentile: number;
  tier: Tier;
};

export class ModelParseError extends TaggedError("ModelParseError")<{ path: string; message: string }> {}

const countNumbers = (text: string) => text.match(/\d+(?:[.,/]\d+)*/g)?.length ?? 0;

const features = (prompt: string, count: TokenCounter) => {
  const tokens = count(prompt);
  const numbers = countNumbers(prompt);
  return { tokens, numbers, logTokens: Math.log1p(tokens), logNumbers: Math.log1p(numbers) };
};

/** Value at fraction q (0..1) of an ascending array, linearly interpolated. */
const quantile = (sorted: readonly number[], q: number) => {
  const at = q * (sorted.length - 1);
  const lo = Math.floor(at);
  const a = sorted[lo] ?? 0;
  const b = sorted[Math.min(lo + 1, sorted.length - 1)] ?? a;
  return a + (b - a) * (at - lo);
};

/** Percentile 0..100 of `value` among the stored quantiles. */
const percentileOf = (quantiles: readonly number[], value: number) => {
  const i = quantiles.findIndex((q) => q >= value);
  if (i === -1) return 100;
  if (i === 0) return 0;
  const lo = quantiles[i - 1] ?? 0;
  const hi = quantiles[i] ?? lo;
  return i - 1 + (hi === lo ? 0 : (value - lo) / (hi - lo));
};

const tierOf = (tiers: DifficultyModel["tiers"], difficulty: number): Tier =>
  difficulty >= tiers.hardFrom ? "hard" : difficulty >= tiers.mediumFrom ? "medium" : "easy";

/**
 * Fits baseₖ, wₜ and wₙ. Each row gets a one-hot column per labelled type (no intercept,
 * so each type's column weight is its base directly), plus ln(1+T) and ln(1+N).
 */
const fitWeights = (
  rows: readonly DatasetRow[],
  count: TokenCounter,
): Result<DifficultyWeights, SingularFitError> => {
  const types = [...new Set(rows.map((r) => r.type))].sort();
  const fs = rows.map((r) => features(r.prompt, count));
  const center = {
    logTokens: fs.reduce((s, f) => s + f.logTokens, 0) / fs.length,
    logNumbers: fs.reduce((s, f) => s + f.logNumbers, 0) / fs.length,
  };
  const X = rows.map((r, i) => {
    const f = fs[i] ?? features(r.prompt, count);
    return [
      ...types.map((t) => (t === r.type ? 1 : 0)),
      f.logTokens - center.logTokens,
      f.logNumbers - center.logNumbers,
    ];
  });
  return leastSquares(
    X,
    rows.map((r) => r.difficulty),
  ).map((beta) => ({
    base: Object.fromEntries(types.map((t, i) => [t, beta[i] ?? 0])),
    tokens: beta[types.length] ?? 0,
    numbers: beta[types.length + 1] ?? 0,
    center,
  }));
};

type Scorer = Pick<DifficultyModel, "classifier" | "weights" | "quantiles" | "tiers">;

const score = (model: Scorer, prompt: string, count: TokenCounter): Breakdown => {
  const types = NaiveBayes.predict(model.classifier, prompt);
  const f = features(prompt, count);
  const terms = {
    type: types.reduce((sum, t) => sum + t.p * (model.weights.base[t.type] ?? 0), 0),
    tokens: model.weights.tokens * (f.logTokens - model.weights.center.logTokens),
    numbers: model.weights.numbers * (f.logNumbers - model.weights.center.logNumbers),
  };
  const difficulty = terms.type + terms.tokens + terms.numbers;
  return {
    types,
    tokens: f.tokens,
    numbers: f.numbers,
    terms,
    difficulty,
    percentile: percentileOf(model.quantiles, difficulty),
    tier: tierOf(model.tiers, difficulty),
  };
};

const evaluate = (model: Scorer, rows: readonly DatasetRow[], count: TokenCounter): Evaluation => {
  const mean = rows.reduce((s, r) => s + r.difficulty, 0) / rows.length;
  let ssRes = 0;
  let ssTot = 0;
  let absErr = 0;
  let typeHits = 0;
  let tierHits = 0;
  for (const r of rows) {
    const b = score(model, r.prompt, count);
    const err = r.difficulty - b.difficulty;
    ssRes += err * err;
    ssTot += (r.difficulty - mean) ** 2;
    absErr += Math.abs(err);
    if (b.types[0]?.type === r.type) typeHits++;
    if (b.tier === tierOf(model.tiers, r.difficulty)) tierHits++;
  }
  return {
    rows: rows.length,
    r2: 1 - ssRes / ssTot,
    mae: absErr / rows.length,
    rmse: Math.sqrt(ssRes / rows.length),
    typeAccuracy: typeHits / rows.length,
    tierAccuracy: tierHits / rows.length,
  };
};

const train = (rows: readonly DatasetRow[], count: TokenCounter): Result<Scorer, SingularFitError> => {
  const sorted = rows.map((r) => r.difficulty).sort((a, b) => a - b);
  const classifier = NaiveBayes.train(rows.map((r) => ({ text: r.prompt, type: r.type })));
  return fitWeights(rows, count).map((weights) => ({
    classifier,
    weights,
    quantiles: Array.from({ length: 101 }, (_, i) => quantile(sorted, i / 100)),
    tiers: { mediumFrom: quantile(sorted, 1 / 3), hardFrom: quantile(sorted, 2 / 3) },
  }));
};

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isNumberRecord = (v: unknown): v is Record<string, number> => isRecord(v) && Object.values(v).every(isNumber);

const parseModel = (json: unknown): Result<DifficultyModel, ModelParseError> => {
  const fail = (path: string, expected: string) =>
    Result.err(
      new ModelParseError({
        path,
        message: `model/difficulty-model.json: "${path}" should be ${expected}. Regenerate it with \`bun run calibrate\`.`,
      }),
    );
  if (!isRecord(json) || json.version !== 1) return fail("version", "1");
  const { classifier, weights, quantiles, tiers, holdout } = json;
  if (!isRecord(classifier) || !isNumber(classifier.vocabularySize) || !Array.isArray(classifier.classes)) {
    return fail("classifier", "{ vocabularySize, classes[] }");
  }
  const classes: NaiveBayes["classes"] = [];
  for (const [i, c] of classifier.classes.entries()) {
    if (!isRecord(c) || typeof c.type !== "string" || !isNumber(c.docs) || !isNumber(c.words) || !isNumberRecord(c.counts)) {
      return fail(`classifier.classes[${i}]`, "{ type, docs, words, counts }");
    }
    classes.push({ type: c.type, docs: c.docs, words: c.words, counts: c.counts });
  }
  const center = isRecord(weights) && isRecord(weights.center) ? weights.center : {};
  if (
    !isRecord(weights) ||
    !isNumberRecord(weights.base) ||
    !isNumber(weights.tokens) ||
    !isNumber(weights.numbers) ||
    !isNumber(center.logTokens) ||
    !isNumber(center.logNumbers)
  ) {
    return fail("weights", "{ base: { type: number }, tokens, numbers, center: { logTokens, logNumbers } }");
  }
  if (!Array.isArray(quantiles) || quantiles.length !== 101 || !quantiles.every(isNumber)) {
    return fail("quantiles", "101 numbers");
  }
  if (!isRecord(tiers) || !isNumber(tiers.mediumFrom) || !isNumber(tiers.hardFrom)) {
    return fail("tiers", "{ mediumFrom: number, hardFrom: number }");
  }
  const h = isRecord(holdout) ? holdout : {};
  const { rows, r2, mae, rmse, typeAccuracy, tierAccuracy } = h;
  if (
    !isNumber(rows) ||
    !isNumber(r2) ||
    !isNumber(mae) ||
    !isNumber(rmse) ||
    !isNumber(typeAccuracy) ||
    !isNumber(tierAccuracy)
  ) {
    return fail("holdout", "{ rows, r2, mae, rmse, typeAccuracy, tierAccuracy } numbers");
  }
  return Result.ok({
    version: 1,
    classifier: { vocabularySize: classifier.vocabularySize, classes },
    weights: {
      base: weights.base,
      tokens: weights.tokens,
      numbers: weights.numbers,
      center: { logTokens: center.logTokens, logNumbers: center.logNumbers },
    },
    quantiles,
    tiers: { mediumFrom: tiers.mediumFrom, hardFrom: tiers.hardFrom },
    holdout: { rows, r2, mae, rmse, typeAccuracy, tierAccuracy },
  });
};

export const Difficulty = {
  countNumbers,
  train,
  score,
  evaluate,
  parse: parseModel,
} as const;

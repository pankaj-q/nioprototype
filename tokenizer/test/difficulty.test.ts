import { describe, expect, test } from "bun:test";
import { Dataset, type DatasetRow } from "../src/dataset";
import { Difficulty, type DifficultyModel } from "../src/difficulty";
import { leastSquares } from "../src/least-squares";
import { NaiveBayes } from "../src/naive-bayes";
import type { TokenCounter } from "../src/token-counter";

describe("Dataset", () => {
  test("parses quoted fields with commas, quotes and newlines", () => {
    expect(Dataset.parseCsv('a,"b, ""c""\nd",e\n1,2,3\n')).toEqual([
      ["a", 'b, "c"\nd', "e"],
      ["1", "2", "3"],
    ]);
  });

  test("rejects a file without the expected header", () => {
    const parsed = Dataset.parse("id,prompt\n1,hi\n");
    expect(parsed.isErr()).toBe(true);
  });

  test("rejects a row with a non-numeric difficulty", () => {
    const parsed = Dataset.parse("id,prompt,type,difficulty\n1,hi,general,hard\n");
    expect(parsed.isErr() && parsed.error.line).toBe(2);
  });
});

describe("leastSquares", () => {
  test("recovers exact coefficients from noiseless data", () => {
    const X = [
      [1, 2, 0],
      [1, -1, 3],
      [1, 4, 1],
      [1, 0, -2],
      [1, 5, 5],
    ];
    const beta = [0.5, -1.25, 2];
    const y = X.map((x) => x.reduce((s, v, i) => s + v * (beta[i] ?? 0), 0));
    const fit = leastSquares(X, y);
    if (fit.isErr()) throw fit.error;
    fit.value.forEach((b, i) => expect(b).toBeCloseTo(beta[i] ?? NaN, 9));
  });

  test("fails when a column copies another", () => {
    expect(leastSquares([[1, 1], [2, 2], [3, 3]], [1, 2, 3]).isErr()).toBe(true);
  });
});

describe("NaiveBayes", () => {
  const model = NaiveBayes.train([
    { text: "Translate hello to French", type: "translation" },
    { text: "Translate cat to Spanish", type: "translation" },
    { text: "What is 4 plus 5?", type: "math" },
    { text: "Compute 12 times 3", type: "math" },
  ]);

  test("picks the type whose words the prompt shares", () => {
    expect(NaiveBayes.predict(model, "Translate dog to German")[0]?.type).toBe("translation");
    expect(NaiveBayes.predict(model, "What is 7 times 8?")[0]?.type).toBe("math");
  });

  test("returns probabilities that sum to 1", () => {
    const sum = NaiveBayes.predict(model, "anything at all").reduce((s, t) => s + t.p, 0);
    expect(sum).toBeCloseTo(1, 12);
  });
});

describe("Difficulty", () => {
  // Word count stands in for the tokenizer ensemble so the test runs offline.
  const words: TokenCounter = (text) => text.split(/\s+/).filter(Boolean).length;
  const base: Record<string, number> = { easy: -1, hard: 1 };
  const prompts: [string, string][] = [
    ["easy", "name a colour"],
    ["easy", "what colour is the sky on a clear day"],
    ["easy", "spell cat"],
    ["easy", "say 1 word"],
    ["hard", "add 3 and 4 then 5"],
    ["hard", "multiply 12 by 7 and divide by 2 then add 9 and 11"],
    ["hard", "solve x"],
    ["hard", "integrate 2 x over 0 to 10 and explain each step in detail"],
  ];
  // Labels generated from the formula itself, so training must recover these exact weights.
  const T = 0.6;
  const N = 0.4;
  const raw = prompts.map(([type, prompt]) => ({
    type,
    prompt,
    lt: Math.log1p(words(prompt)),
    ln: Math.log1p(Difficulty.countNumbers(prompt)),
  }));
  const mt = raw.reduce((s, r) => s + r.lt, 0) / raw.length;
  const mn = raw.reduce((s, r) => s + r.ln, 0) / raw.length;
  const rows: DatasetRow[] = raw.map((r, i) => ({
    id: i + 1,
    prompt: r.prompt,
    type: r.type,
    difficulty: (base[r.type] ?? 0) + T * (r.lt - mt) + N * (r.ln - mn),
  }));

  const trained = Difficulty.train(rows, words);
  if (trained.isErr()) throw trained.error;
  const model = trained.value;

  test("training recovers the weights that generated the labels", () => {
    expect(model.weights.tokens).toBeCloseTo(T, 9);
    expect(model.weights.numbers).toBeCloseTo(N, 9);
    expect(model.weights.base.easy).toBeCloseTo(-1, 9);
    expect(model.weights.base.hard).toBeCloseTo(1, 9);
  });

  test("the score is the sum of its three terms", () => {
    const b = Difficulty.score(model, "add 2 and 2", words);
    expect(b.difficulty).toBeCloseTo(b.terms.type + b.terms.tokens + b.terms.numbers, 12);
    expect(b.numbers).toBe(2);
  });

  test("more numbers to carry makes the same prompt harder", () => {
    const fewer = Difficulty.score(model, "add these values together", words);
    const more = Difficulty.score(model, "add 3 4 5 6", words);
    expect(more.terms.numbers).toBeGreaterThan(fewer.terms.numbers);
  });

  test("a saved model parses back unchanged and junk is rejected", () => {
    const saved: DifficultyModel = { version: 1, ...model, holdout: Difficulty.evaluate(model, rows, words) };
    const parsed = Difficulty.parse(JSON.parse(JSON.stringify(saved)));
    if (parsed.isErr()) throw parsed.error;
    expect(parsed.value).toEqual(saved);
    expect(Difficulty.parse({ version: 1, weights: {} }).isErr()).toBe(true);
  });
});

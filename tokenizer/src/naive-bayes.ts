/**
 * Multinomial Naive Bayes over prompt words, used to guess a prompt's task type.
 *
 *   P(type | prompt) ∝ P(type) · Π P(word | type)
 *   P(word | type)   = (count(word, type) + 1) / (words(type) + |V|)    (Laplace smoothing)
 *
 * Counts are stored sparsely so the trained model stays a small JSON file.
 */
export type NaiveBayes = {
  vocabularySize: number;
  classes: {
    type: string;
    /** Prompts of this type in the training set. */
    docs: number;
    /** Total words across those prompts. */
    words: number;
    counts: Record<string, number>;
  }[];
};

export type TypeProbability = { type: string; p: number };

/** Lower-cased letter runs; every number becomes one `<num>` word. */
const words = (text: string) =>
  (text.toLowerCase().match(/\p{L}+|\d+(?:[.,/]\d+)*/gu) ?? []).map((w) => (/^\d/.test(w) ? "<num>" : w));

export const NaiveBayes = {
  words,

  train: (examples: readonly { text: string; type: string }[]): NaiveBayes => {
    const byType = new Map<string, NaiveBayes["classes"][number]>();
    const vocabulary = new Set<string>();
    for (const { text, type } of examples) {
      const c = byType.get(type) ?? { type, docs: 0, words: 0, counts: {} };
      byType.set(type, c);
      c.docs++;
      for (const w of words(text)) {
        c.words++;
        c.counts[w] = (c.counts[w] ?? 0) + 1;
        vocabulary.add(w);
      }
    }
    return {
      vocabularySize: vocabulary.size,
      classes: [...byType.values()].sort((a, b) => a.type.localeCompare(b.type)),
    };
  },

  /** Posterior over every known type, most likely first. Probabilities sum to 1. */
  predict: (model: NaiveBayes, text: string): TypeProbability[] => {
    const tokens = words(text);
    const totalDocs = model.classes.reduce((n, c) => n + c.docs, 0);
    const logScores = model.classes.map((c) => {
      const denom = Math.log(c.words + model.vocabularySize);
      let score = Math.log(c.docs / totalDocs);
      for (const w of tokens) score += Math.log((c.counts[w] ?? 0) + 1) - denom;
      return score;
    });
    // Softmax, shifted by the max so exp() cannot underflow to all zeros.
    const max = Math.max(...logScores);
    const exps = logScores.map((s) => Math.exp(s - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return model.classes
      .map((c, i) => ({ type: c.type, p: (exps[i] ?? 0) / sum }))
      .sort((a, b) => b.p - a.p);
  },
} as const;

import { Result, TaggedError } from "better-result";

export class SingularFitError extends TaggedError("SingularFitError")<{
  column: number;
  message: string;
}> {}

/**
 * Ordinary least squares: the β that minimises Σ (yᵢ − xᵢ·β)².
 * Solves the normal equations (XᵀX) β = Xᵀy by Gauss-Jordan elimination with partial pivoting.
 */
export const leastSquares = (
  X: readonly (readonly number[])[],
  y: readonly number[],
): Result<number[], SingularFitError> => {
  const k = X[0]?.length ?? 0;
  // Augmented matrix [XᵀX | Xᵀy].
  const A = Array.from({ length: k }, (_, a) => {
    const row = Array.from({ length: k + 1 }, () => 0);
    X.forEach((x, i) => {
      const xa = x[a] ?? 0;
      for (let b = 0; b < k; b++) row[b] = (row[b] ?? 0) + xa * (x[b] ?? 0);
      row[k] = (row[k] ?? 0) + xa * (y[i] ?? 0);
    });
    return row;
  });

  for (let c = 0; c < k; c++) {
    let pivot = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(A[r]?.[c] ?? 0) > Math.abs(A[pivot]?.[c] ?? 0)) pivot = r;
    const pivotRow = A[pivot];
    const current = A[c];
    if (!pivotRow || !current) break;
    A[c] = pivotRow;
    A[pivot] = current;
    const p = pivotRow[c] ?? 0;
    if (Math.abs(p) < 1e-12) {
      return Result.err(
        new SingularFitError({
          column: c,
          message: `Feature column ${c} is constant or a copy of other columns, so its weight is not determined. Drop it or add training rows that vary it.`,
        }),
      );
    }
    for (let r = 0; r < k; r++) {
      const row = A[r];
      if (r === c || !row) continue;
      const f = (row[c] ?? 0) / p;
      for (let j = c; j <= k; j++) row[j] = (row[j] ?? 0) - f * (pivotRow[j] ?? 0);
    }
  }
  return Result.ok(A.map((row, i) => (row[k] ?? 0) / (row[i] ?? 1)));
};

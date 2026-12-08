import { Result, TaggedError } from "better-result";

/** One labelled prompt from data/difficulty-dataset.csv. */
export type DatasetRow = {
  id: number;
  prompt: string;
  type: string;
  difficulty: number;
};

export class DatasetParseError extends TaggedError("DatasetParseError")<{
  line: number;
  message: string;
}> {}

/** RFC 4180 CSV: quoted fields may hold commas, newlines and doubled quotes. */
const parseCsv = (text: string) => {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += ch;
  }
  if (field !== "" || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows;
};

const HEADER = ["id", "prompt", "type", "difficulty"];

export const Dataset = {
  parseCsv,

  /** Parses the `id,prompt,type,difficulty` CSV, rejecting the whole file on the first bad row. */
  parse: (text: string): Result<DatasetRow[], DatasetParseError> => {
    const [header, ...body] = parseCsv(text);
    if (header?.join(",") !== HEADER.join(",")) {
      return Result.err(
        new DatasetParseError({
          line: 1,
          message: `Expected header "${HEADER.join(",")}", got "${header?.join(",") ?? ""}". Re-export the dataset with only these four columns.`,
        }),
      );
    }
    const rows: DatasetRow[] = [];
    for (const [i, cells] of body.entries()) {
      if (cells.length === 1 && cells[0] === "") continue;
      const [id, prompt, type, difficulty] = cells;
      const idNum = Number(id);
      const difficultyNum = Number(difficulty);
      if (cells.length !== 4 || !prompt || !type || !Number.isInteger(idNum) || !Number.isFinite(difficultyNum)) {
        return Result.err(
          new DatasetParseError({
            line: i + 2,
            message: `Row ${i + 2} is not "id,prompt,type,difficulty" with a numeric id and difficulty: ${JSON.stringify(cells)}. No model was written; fix the row and rerun.`,
          }),
        );
      }
      rows.push({ id: idNum, prompt, type, difficulty: difficultyNum });
    }
    return Result.ok(rows);
  },
} as const;

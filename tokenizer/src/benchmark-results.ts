import { appendFile, mkdir, readdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { RUNS, selectModels, type benchmarkPrompt, type BenchmarkModel, type BenchmarkRun } from "./ollama-benchmark";

type ClipboardCommand = { file: string; args: string[] };

export function clipboardCommand(platform: NodeJS.Platform): ClipboardCommand | undefined {
  if (platform === "darwin") return { file: "pbcopy", args: [] };
  if (platform === "linux") return { file: "xclip", args: ["-selection", "clipboard"] };
  if (platform === "win32") return {
    file: "powershell.exe",
    args: ["-NoProfile", "-NonInteractive", "-Command", [
      "$ErrorActionPreference = 'Stop'",
      "[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)",
      "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
    ].join("; ")],
  };
}

async function copyToClipboard(text: string, resultsPath: string) {
  const command = clipboardCommand(process.platform);
  const executable = command && Bun.which(command.file);
  if (command && executable) {
    try {
      const input = process.platform === "win32" ? text.replaceAll("\n", "\r\n") : text;
      const copy = Bun.spawn([executable, ...command.args], { stdin: new Blob([input]), stdout: "ignore", stderr: "inherit" });
      if (await copy.exited === 0) return { copied: true } as const;
    } catch (error) {
      console.error(`Could not start ${command.file}.`, error);
    }
  }
  const path = resultsPath.replace(/(?:\.ndjson)?$/i, ".tsv");
  await writeFile(path, text);
  return { copied: false, path, command: command?.file } as const;
}

type Selection = {
  title?: string;
  layout?: { firstDataRow: number; rowsPerPrompt?: number; columns: Record<string, string> };
  first: number;
  last: number;
  headerRow?: number;
  promptRows: number[];
  models: BenchmarkModel[];
};

type SavedRow = { row: number; prompt: string; results: Awaited<ReturnType<typeof benchmarkPrompt>> };

const directory = resolve(import.meta.dir, "../.cache/ollama-benchmark");
const metrics = ["Response", "TTFT (ms)", "Latency (ms)", "Input tokens", "Output tokens", "Status"];
const cellLimit = 50_000;

export async function createResultsFile(selection: Selection) {
  await mkdir(directory, { recursive: true, mode: 0o700 });
  const timestamp = new Date().toISOString().replaceAll(":", "-");
  const path = join(directory, `${timestamp}-${crypto.randomUUID()}.ndjson`);
  await writeFile(path, JSON.stringify({ version: 1, ...selection }) + "\n", { flag: "wx", mode: 0o600 });
  return {
    path,
    append: (row: SavedRow) => appendFile(path, JSON.stringify(row) + "\n"),
  };
}

async function latestResultsFile() {
  const names = await readdir(directory).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  const name = names.filter((name) => name.endsWith(".ndjson")).sort().at(-1);
  if (!name) throw new Error("No saved benchmark results. Run the benchmark first.");
  return join(directory, name);
}

function clipboardText(value: string) {
  const line = value.replace(/\r\n|[\n\r\u2028\u2029]/g, "\\n").replaceAll("\t", "\\t").replaceAll("\0", "\\0");
  return /^\s*[="'+@-]/.test(line) ? `'${line}` : line;
}

function fitCell(text: string) {
  return text.slice(0, cellLimit).replace(/[\uD800-\uDBFF]$/, "");
}

function runCells(run: BenchmarkRun) {
  const response = clipboardText(run.response);
  const shortened = response.length > cellLimit ? "Response shortened for Sheets. Full text in results file." : null;
  const status = [shortened, run.issue].filter(Boolean).join(" ") || "OK";
  return [fitCell(response), run.ttftMs ?? "", run.latencyMs ?? "", run.inputTokens ?? "", run.outputTokens ?? "",
    fitCell(clipboardText(status))];
}

// Results-tab block: 11 columns per model (no gap — blocks are adjacent).
// Columns: Response, TTFT (ms), Rating, Input Token, Output Token,
// Q (Quality), Baseline TTFT, Normalized TTFT, T (Latency), Difficulty, Extra.
// Evaluation columns stay blank for manual scoring.
const BLOCK_WIDTH = 11;

function sheetRunRow(run: BenchmarkRun) {
  const extra = run.issue ? `Issue: ${run.issue}` : `Latency (ms) ${run.latencyMs ?? ""}`;
  return [
    fitCell(clipboardText(run.response)),
    run.ttftMs ?? "",
    "", // Rating
    run.inputTokens ?? "",
    run.outputTokens ?? "",
    "", // Q (Quality)
    "", // Baseline TTFT
    "", // Normalized TTFT
    "", // T (Latency)
    "", // Difficulty
    fitCell(clipboardText(extra)),
  ];
}

function promptRowsToOrdered(savedRows: Map<number, SavedRow>, selection: Selection) {
  const rows: number[] = [];
  for (const row of selection.promptRows) {
    if (!savedRows.has(row)) break; // results are saved in prompt order; stop at the first gap
    rows.push(row);
  }
  return rows;
}

export async function copyResults(file?: string, modelName?: string) {
  const path = file ? resolve(file) : await latestResultsFile();
  const lines = (await Bun.file(path).text()).split("\n");
  lines.pop(); // Ignore a partial write if the benchmark was interrupted.
  const header = lines.shift();
  if (!header) throw new Error(`No benchmark data in ${path}.`);
  const selection = JSON.parse(header) as Selection & { version: number };
  if (selection.version !== 1) throw new Error(`Unsupported benchmark results file ${path}.`);

  const savedRows = new Map<number, SavedRow>();
  for (const line of lines) {
    const saved = JSON.parse(line) as SavedRow;
    savedRows.set(saved.row, saved);
  }
  if (!savedRows.size) throw new Error(`No finished prompts in ${path}.`);

  const { last, models, layout } = selection;
  const rowsPerPrompt = layout?.rowsPerPrompt;
  if (layout && rowsPerPrompt !== 8) {
    throw new Error("This results file was saved with the old one-row-per-prompt Sheet layout. Re-run the benchmark so the results use the 8-rows-per-prompt tab.");
  }

  let selected = selectModels(models, modelName);

  let pasteColumn: string | undefined;
  if (layout) {
    const labels = Object.keys(layout.columns);
    selected = selected.toSorted((a, b) => labels.indexOf(a.label) - labels.indexOf(b.label));
    const start = labels.indexOf(selected[0]!.label);
    if (start < 0 || selected.some(({ label }, index) => label !== labels[start + index])) {
      throw new Error("These model blocks are separated in the Sheet. Use --copy --model with one model name at a time.");
    }
    pasteColumn = layout.columns[selected[0]!.label];
  }

  const headers = selected.flatMap(({ label }) => Array.from({ length: RUNS }, (_, index) =>
    metrics.map((metric) => `${label} Run ${index + 1} ${metric}`),
  ).flat());
  const modelWidth = layout ? BLOCK_WIDTH : RUNS * metrics.length;
  const blank = Array<string>(modelWidth).fill("");

  let first: number;
  let lastOutput: number;
  let firstMissing: number | undefined;
  let tsv: string;

  if (layout) {
    const orderedRows = promptRowsToOrdered(savedRows, selection);
    if (!orderedRows.length) throw new Error(`No finished prompt rows to paste from ${path}.`);
    firstMissing = orderedRows.length < selection.promptRows.length
      ? selection.promptRows[orderedRows.length]
      : undefined;
    first = orderedRows[0]!;
    lastOutput = orderedRows.at(-1)! + 7;
    // One output row per run: prompt group k, run j lands on sheet row group + j.
    tsv = Array.from({ length: orderedRows.length * 8 }, (_, index) => {
      const group = orderedRows[Math.floor(index / 8)]!;
      const run = index % 8;
      return selected.flatMap(({ label }) => {
        const runs = savedRows.get(group)?.results.find(({ model }) => model.label === label)?.runs;
        if (!runs) return blank;
        if (runs.length !== RUNS) throw new Error(`Saved row ${group} for ${label} has ${runs.length} responses. Expected ${RUNS}.`);
        const current = runs[run];
        return current ? sheetRunRow(current) : blank;
      }).join("\t");
    }).join("\n");
  } else {
    firstMissing = selection.promptRows.find((row) => !savedRows.has(row));
    const end = firstMissing === undefined ? last : firstMissing - 1;
    first = selection.first;
    if (end < first) throw new Error(`No finished prompt rows to paste from ${path}.`);
    lastOutput = end;
    tsv = Array.from({ length: end - first + 1 }, (_, offset) => {
      const row = first + offset;
      if (row === selection.headerRow) return headers.join("\t");
      const saved = savedRows.get(row);
      return selected.flatMap(({ label }) => {
        const runs = saved?.results.find(({ model }) => model.label === label)?.runs;
        if (!runs) return blank;
        if (runs.length !== RUNS) throw new Error(`Saved row ${row} for ${label} has ${runs.length} responses. Expected ${RUNS}.`);
        return runs.flatMap(runCells);
      }).join("\t");
    }).join("\n");
  }

  const destination = await copyToClipboard(tsv, path);
  const rowCount = lastOutput - first + 1;
  if (destination.copied) {
    console.log(`Copied ${rowCount} rows by ${selected.length * modelWidth} columns from ${path}.`);
  } else {
    const reason = destination.command ? `${destination.command} could not copy to the clipboard.` : "Clipboard copying is unavailable on this platform.";
    console.log(`${reason} Wrote ${rowCount} rows to ${destination.path}. Paste the TSV starting at the cell below.`);
  }

  if (pasteColumn) {
    console.log(`Paste into ${pasteColumn}${first} on the linked Sheet tab. The block covers rows ${first}–${lastOutput}, one row per run.`);
  } else if (selection.title) {
    const rows = first === lastOutput ? `row ${first}` : `rows ${first}–${lastOutput}`;
    console.log(`In ${selection.title}, select the first result column on row ${first} and paste. The block covers ${rows}.`);
  }
  if (firstMissing !== undefined) console.log(`Copied results through row ${lastOutput}. The run has pending prompts starting at row ${firstMissing}.`);
}

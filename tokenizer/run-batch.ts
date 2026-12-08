// One-off driver: benchmark the first N prompts from the Restructured Dataset
// sheet and save results locally as JSON lines. Prompts are read from a CSV
// export of the sheet (no Google credentials needed for reading).
import { appendFile, writeFile, mkdir } from "node:fs/promises";
import { benchmarkPrompt, checkModels, errorMessage, type OllamaConfig } from "./src/ollama-benchmark";

const COUNT = Number(process.env.BATCH_COUNT ?? 100);
const CSV = process.env.BATCH_CSV ?? "/tmp/restruct-sheet.csv";
const OUT = process.env.BATCH_OUT ?? "/tmp/lfm-batch-results.ndjson";
const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://127.0.0.1:11434";
const MODEL_ID = process.env.MODEL_LFM_2_5 ?? "lfm2.5:latest";

type Row = { id: string; prompt: string; sheetRow: number };

function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i += 1; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c === "\r") { /* skip */ }
    else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows;
}

async function main() {
  const csv = await Bun.file(CSV).text();
  const rows = parseCsv(csv);
  // Column B (index 1) holds prompts; data starts at sheet row 4 (after 3 header rows).
  const prompts: Row[] = [];
  const seen = new Set<string>();
  for (let i = 3; i < rows.length; i += 1) {
    const r = rows[i];
    const prompt = (r[1] ?? "").trim();
    if (!prompt) continue;
    const key = `${r[0]}|${prompt}`;
    if (seen.has(key)) continue;
    seen.add(key);
    prompts.push({ id: r[0], prompt, sheetRow: i + 1 });
    if (prompts.length >= COUNT) break;
  }
  if (!prompts.length) throw new Error("No prompts found in the CSV.");

  const config: OllamaConfig = {
    baseUrl: OLLAMA_URL.replace(/\/+$/, ""),
    models: [{ label: "LFM 2.5", id: MODEL_ID }],
    parallelism: 1,
    timeoutMs: 600_000,
  };
  await checkModels(config);

  await mkdir("/tmp/lfm-batch", { recursive: true });
  await writeFile(OUT, "");
  console.log(`Benchmarking ${prompts.length} prompts x 8 runs of ${MODEL_ID}.`);

  for (let i = 0; i < prompts.length; i += 1) {
    const { id, prompt, sheetRow } = prompts[i];
    const results = await benchmarkPrompt(config, prompt);
    const runs = results[0].runs;
    await appendFile(OUT, JSON.stringify({ id, prompt, sheetRow, runs }) + "\n");
    const issues = runs.filter((r) => r.issue).length;
    console.log(`[${i + 1}/${prompts.length}] row ${sheetRow} id ${id} done. issues: ${issues}`);
  }
  console.log(`All done. Results in ${OUT}`);
}

main().catch((error: unknown) => {
  console.error(errorMessage(error));
  process.exitCode = 1;
});

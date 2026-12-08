import { parseArgs } from "node:util";
import { auth, sheets } from "@googleapis/sheets";
import { copyResults, createResultsFile } from "./src/benchmark-results";
import { openPromptSheet, openPublicPromptSheet } from "./src/benchmark-sheet";
import { benchmarkPrompt, checkModels, errorMessage, RUNS, selectModels, type OllamaConfig } from "./src/ollama-benchmark";

const SHEET_URL = "https://docs.google.com/spreadsheets/d/1ARIK1-lqjBNYM70BF_gqBje3pI1IPngyfEGV2EEi2uo/edit?gid=742620296#gid=742620296";
const GOOGLE_CREDENTIALS_FILE = "";
const SOURCE_TAB = "";
const PROMPT_HEADER = "";
const HEADER_ROW = "2";

const OLLAMA_URL = "http://127.0.0.1:11434";
const OLLAMA_OPTIONS = "";
const OLLAMA_TIMEOUT_MS = "";
const PARALLEL_MODELS = "";

const MODEL_IDS = {
  "LFM 2.5": "lfm2.5:latest",
  "Llama 3.1": "",
  "Mistral 7B": "",
  "Granite 4.2": "",
  "LFM3 Omni": "",
};

function positiveInt(name: string, setting: string, fallback: number) {
  const value = setting.trim() ? Number(setting) : fallback;
  if (!Number.isSafeInteger(value) || value < 1) throw new Error(`${name} must be a positive integer.`);
  return value;
}

function readConfig(modelName?: string): OllamaConfig {
  const models = Object.entries(MODEL_IDS).flatMap(([label, id]) => id.trim() ? [{ label, id: id.trim() }] : []);
  if (!models.length) throw new Error("Set at least one entry in MODEL_IDS in tokenizer/benchmark.ts.");

  const baseUrl = OLLAMA_URL.trim() || "http://127.0.0.1:11434";
  const url = URL.parse(baseUrl);
  if (!url || !["http:", "https:"].includes(url.protocol) || url.search || url.hash) {
    throw new Error("OLLAMA_URL must be an HTTP or HTTPS base URL.");
  }
  let options: Record<string, unknown> | undefined;
  const rawOptions = OLLAMA_OPTIONS.trim();
  if (rawOptions) {
    const parsed: unknown = JSON.parse(rawOptions);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("OLLAMA_OPTIONS must be a JSON object.");
    }
    options = parsed as Record<string, unknown>;
  }

  return {
    baseUrl: baseUrl.replace(/\/+$/, ""),
    models: selectModels(models, modelName),
    options,
    parallelism: positiveInt("PARALLEL_MODELS", PARALLEL_MODELS, 2),
    timeoutMs: positiveInt("OLLAMA_TIMEOUT_MS", OLLAMA_TIMEOUT_MS, 600_000),
  };
}

async function main() {
  const { values } = parseArgs({ options: {
    prompt: { type: "string" },
    copy: { type: "boolean" },
    file: { type: "string" },
    model: { type: "string" },
    help: { type: "boolean", short: "h" },
  } });
  if (values.help) {
    console.log("Run `bun run benchmark` to benchmark a Google Sheets range and save results locally.\n" +
      "Run `bun run benchmark --prompt \"Your prompt\"` to benchmark one prompt without Google Sheets.\n" +
      "Run `bun run benchmark --copy` to copy the latest saved results. Use `--file <path>` to choose a run.\n" +
      "Use `--model <name>` to benchmark or copy results for one configured model.\n" +
      "Set your Ollama model IDs and Sheet URL at the top of tokenizer/benchmark.ts.");
    return;
  }
  if (values.copy) {
    if (values.prompt !== undefined) throw new Error("Run --copy and --prompt as separate commands.");
    await copyResults(values.file, values.model);
    return;
  }
  if (values.file !== undefined) throw new Error("Use --file with --copy.");
  const config = readConfig(values.model);

  if (values.prompt !== undefined) {
    if (!values.prompt.trim()) throw new Error("Enter a non-empty prompt.");
    await checkModels(config);
    const file = await createResultsFile({ first: 1, last: 1, models: config.models, promptRows: [1] });
    const results = await benchmarkPrompt(config, values.prompt);
    await file.append({ row: 1, prompt: values.prompt, results });
    console.log(JSON.stringify(results, null, 2));
    console.error(`Saved to ${file.path}`);
    if (results.some(({ runs }) => runs.some(({ issue }) => issue))) process.exitCode = 1;
    return;
  }

  const link = SHEET_URL.trim();
  if (!link) throw new Error("Set SHEET_URL in tokenizer/benchmark.ts or use --prompt for a single prompt.");
  const sheetConfig = {
    tab: SOURCE_TAB.trim() || undefined,
    header: PROMPT_HEADER.trim() || "Prompt",
    headerRow: positiveInt("HEADER_ROW", HEADER_ROW, 1),
  };
  const keyFilename = GOOGLE_CREDENTIALS_FILE.trim();
  const client = keyFilename ? new auth.GoogleAuth({
    keyFilename,
    scopes: ["https://www.googleapis.com/auth/spreadsheets.readonly"],
  }) : null;
  const source = client
    ? await openPromptSheet(sheets({ version: "v4", auth: client }), link, sheetConfig)
    : await openPublicPromptSheet(link, sheetConfig);

  const lines = console[Symbol.asyncIterator]();
  let selection: Awaited<ReturnType<typeof source.readPrompts>>;
  try {
    const rangeHelp = source.layout ? "Enter prompt IDs or two Sheet cell addresses." : "Enter row numbers or cell addresses.";
    console.log(`Reading prompts from column ${source.column} in ${source.title}. ${rangeHelp}`);
    process.stdout.write("First prompt: ");
    const first = (await lines.next()).value;
    if (!first) throw new Error("A first prompt is required.");
    process.stdout.write("Last prompt (inclusive): ");
    const last = (await lines.next()).value;
    if (!last) throw new Error("A last prompt is required.");
    selection = await source.readPrompts(first, last);
  } finally {
    await lines.return?.();
  }
  let { prompts, ...range } = selection;
  if (!prompts.length) throw new Error("There are no prompts in that range.");
  // The results Sheet repeats every prompt once per run (8 rows per prompt). Collapse
  // consecutive duplicates so each prompt is benchmarked once, keeping the group's first row.
  const unique: typeof prompts = [];
  for (const prompt of prompts) {
    const previous = unique.at(-1);
    // Skip a row only while it is still inside the previous prompt's 8-row group.
    if (previous && previous.text.trim() === prompt.text.trim() && prompt.row < previous.row + 8) continue;
    unique.push(prompt);
  }
  unique.length !== prompts.length && console.log(`Collapsed ${prompts.length} prompt rows to ${unique.length} unique prompts.`);
  prompts = unique;

  await checkModels(config);
  const file = await createResultsFile({
    ...range,
    title: source.title,
    layout: source.layout,
    models: config.models,
    promptRows: prompts.map(({ row }) => row),
  });
  const requestCount = prompts.length * config.models.length * RUNS;
  console.log(`${requestCount} requests for ${prompts.length} prompts across ${config.models.length} models, using Sheet rows ${range.first}–${range.last}.`);
  console.log(`Saving to ${file.path}`);

  let issueCount = 0;
  let completed = 0;
  for (const { row, text } of prompts) {
    const results = await benchmarkPrompt(config, text);
    await file.append({ row, prompt: text, results });
    issueCount += results.flatMap(({ runs }) => runs).filter(({ issue }) => issue).length;
    completed += 1;
    console.log(`Saved ${source.column}${row} (${completed}/${prompts.length}).`);
  }
  console.log(`Saved all ${requestCount} runs to ${file.path}. Runs with issues: ${issueCount}.`);
  console.log("Run npm run tokens:benchmark -- --copy to copy the latest results.");
  if (issueCount) process.exitCode = 1;
}

main().catch((error: unknown) => {
  console.error(errorMessage(error));
  process.exitCode = 1;
});

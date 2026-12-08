import type { sheets_v4 } from "@googleapis/sheets";
import { Dataset } from "./dataset";

type PromptSheetConfig = { tab?: string; header: string; headerRow: number };

function columnLetter(index: number): string {
  let column = "";
  for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) {
    column = String.fromCharCode(65 + (n - 1) % 26) + column;
  }
  return column;
}

function quotedTab(title: string): string {
  return `'${title.replaceAll("'", "''")}'`;
}

function parseSheetLink(link: string) {
  const url = URL.parse(link);
  const id = url?.pathname.match(/^\/spreadsheets\/(?:u\/\d+\/)?d\/([\w-]+)(?:\/|$)/)?.[1];
  if (url?.origin !== "https://docs.google.com" || !id) throw new Error("Enter a Google Sheets link.");

  const gid = new URLSearchParams(url.hash.slice(1)).get("gid") ?? url.searchParams.get("gid");
  if (gid !== null && !/^\d+$/.test(gid)) throw new Error(`Invalid Google Sheets tab ID ${gid}.`);
  return { id, gid: gid === null ? null : Number(gid) };
}

function resultLayoutFor(id: string, gid: number | null) {
  if (id !== "1ARIK1-lqjBNYM70BF_gqBje3pI1IPngyfEGV2EEi2uo" || gid !== 742620296) return undefined;
  // Results tab column layout (actual from CSV export):
  //   row 1 = group labels, row 2 = section labels, row 3 = col headers, row 4 = first data row
  //   E(4)=Base Model, P(15)=LFM 2.5, AA(26)=Llama 3.1, AL(37)=Mistral 7B, AW(48)=Granite 4.2, BH(59)=LFM3 Omni
  //   Each block: 11 columns (Response, TTFT, Rating, Input Token, Output Token, Q, Baseline TTFT, Normalized TTFT, T, Difficulty, Extra)
  return {
    firstDataRow: 4,
    rowsPerPrompt: 8,
    columns: { "LFM 2.5": "P", "Llama 3.1": "AA", "Mistral 7B": "AL", "Granite 4.2": "AW", "LFM3 Omni": "BH" },
  };
}

type ResultLayout = NonNullable<ReturnType<typeof resultLayoutFor>>;

export const BLOCK_HEADERS = [
  "response", "ttft (ms)", "rating", "input token", "output token", "q (quality)",
  "baseline ttft", "normalized ttft", "t (latency)", "difficulty", "extra",
];

// modelGroupLabels = row 1 (group names like "LFM 2.5 (Hritik)"), headers = row 3 (col headers).
function validateResultHeaders(layout: ResultLayout, _modelGroupLabels: unknown[], headers: unknown[]) {
  const expected = BLOCK_HEADERS.map((header) => header.replace(/[^a-z0-9]/g, ""));
  const normalize = (value: unknown) => String(value).toLowerCase().replace(/[^a-z0-9]/g, "");
  for (const [model, column] of Object.entries(layout.columns)) {
    const start = [...column].reduce((index, letter) => index * 26 + letter.charCodeAt(0) - 64, 0) - 1;
    const block = headers.slice(start, start + expected.length).map((h) => normalize(h));
    if (block.length !== expected.length || block.some((h, idx) => h !== expected[idx])) {
      throw new Error(`The ${model} result headers at ${column}${layout.firstDataRow - 1} no longer match the benchmark layout.`);
    }
  }
}

function parseRow(cell: string, column: string, maxRow?: number) {
  const match = cell.trim().toUpperCase().match(/^\$?([A-Z]+)?\$?([1-9]\d*)$/);
  const row = Number(match?.[2]);
  if (!match || (match[1] && match[1] !== column) || !Number.isSafeInteger(row) || (maxRow !== undefined && row > maxRow)) {
    const bounds = maxRow === undefined ? "a positive row number" : `a row number from 1 to ${maxRow}`;
    throw new Error(`Enter ${bounds} or a cell in column ${column}.`);
  }
  return row;
}

const isPromptId = (value: string) => /^\d+$/.test(value.trim());

function promptSource(
  title: string,
  headers: unknown[],
  config: PromptSheetConfig,
  readColumn: (index: number, start: number, last?: number) => unknown[] | Promise<unknown[]>,
  options: { maxRow?: number; layout?: ResultLayout } = {},
) {
  const { maxRow, layout } = options;
  const columns = headers.flatMap((value, index) =>
    String(value).trim().toLowerCase() === config.header.toLowerCase() ? [index] : [],
  );
  const [index] = columns;
  if (columns.length !== 1 || index === undefined) {
    throw new Error(`Expected one "${config.header}" header in row ${config.headerRow} of ${title}. Found ${columns.length}.`);
  }
  const column = columnLetter(index);
  const idColumn = headers.findIndex((value) => String(value).trim().toLowerCase() === "id");

  async function resolveRows(firstCell: string, lastCell: string) {
    const [firstIsId, lastIsId] = [isPromptId(firstCell), isPromptId(lastCell)];
    if (!layout || (!firstIsId && !lastIsId)) {
      const first = parseRow(firstCell, column, maxRow);
      const last = parseRow(lastCell, column, maxRow);
      if (last < first) throw new Error("The last prompt cell must be at or below the first.");
      return { first, last };
    }
    if (!firstIsId || !lastIsId) throw new Error("Enter two prompt IDs or two Sheet cell addresses.");
    if (idColumn < 0) throw new Error("The benchmark tab needs an ID column to select prompts by ID.");
    const firstId = parseRow(firstCell, column);
    const lastId = parseRow(lastCell, column);
    if (lastId < firstId) throw new Error("The last prompt ID must be at least the first prompt ID.");
    const span = layout.rowsPerPrompt ?? 1;
    // Each prompt ID occupies `span` consecutive rows (one per run), so collapse repeats.
    const rawIds = (await readColumn(idColumn, layout.firstDataRow)).map((value) => Number(value));
    const ids = rawIds.filter((id, index) => index === 0 || id !== rawIds[index - 1]);
    const offset = ids.indexOf(firstId);
    const count = lastId - firstId + 1;
    const selected = ids.slice(offset, offset + count);
    if (offset === -1 || selected.length !== count || selected.some((id, index) => id !== firstId + index)) {
      throw new Error(`Prompt IDs ${firstId}–${lastId} must appear consecutively in the ID column for a single paste. Use cell addresses to select a Sheet row range.`);
    }
    const first = layout.firstDataRow + offset * span;
    return { first, last: first + count * span - 1 };
  }

  return {
    title,
    column,
    layout,
    async readPrompts(firstCell: string, lastCell: string) {
      const { first, last } = await resolveRows(firstCell, lastCell);
      const selection = { first, last, headerRow: config.headerRow };
      const start = Math.max(first, layout?.firstDataRow ?? config.headerRow + 1);
      if (last < start) return { ...selection, prompts: [] };

      const values = await readColumn(index, start, last);
      const prompts = values.flatMap((value, offset) => {
        const text = String(value ?? "");
        return text.trim() ? [{ row: start + offset, text }] : [];
      });
      return { ...selection, prompts };
    },
  };
}

export async function openPublicPromptSheet(link: string, config: PromptSheetConfig) {
  if (config.tab) throw new Error("For a link-accessible Sheet, clear SOURCE_TAB and copy the URL of the tab you want to benchmark.");
  const { id, gid } = parseSheetLink(link);
  const url = new URL(`https://docs.google.com/spreadsheets/d/${id}/export?format=csv`);
  if (gid !== null) url.searchParams.set("gid", String(gid));

  const response = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  if (!response.ok || !response.headers.get("content-type")?.startsWith("text/csv")) {
    throw new Error("Could not download the Sheet as CSV. Use a link that works without signing in, or set GOOGLE_CREDENTIALS_FILE for a private Sheet.");
  }
  const rows = Dataset.parseCsv((await response.text()).replace(/^\uFEFF/, ""));
  const layout = resultLayoutFor(id, gid);
  if (layout) validateResultHeaders(layout, rows[layout.firstDataRow - 4] ?? [], rows[layout.firstDataRow - 2] ?? []);
  return promptSource("the linked Sheet tab", rows[config.headerRow - 1] ?? [], config,
    (index, start, last) => rows.slice(start - 1, last).map((row) => row[index]), { layout });
}

export async function openPromptSheet(api: sheets_v4.Sheets, link: string, config: PromptSheetConfig) {
  const { id, gid } = parseSheetLink(link);
  const document = await api.spreadsheets.get({
    spreadsheetId: id,
    fields: "sheets(properties(sheetId,title,sheetType,hidden,gridProperties(rowCount)))",
  });
  const tabs = (document.data.sheets ?? []).flatMap(({ properties }) =>
    properties?.sheetType === "GRID" ? [properties] : [],
  );
  const tab = config.tab ? tabs.find(({ title }) => title === config.tab)
    : gid === null ? tabs.find(({ hidden }) => !hidden)
    : tabs.find(({ sheetId }) => sheetId === gid);
  const title = tab?.title;
  const maxRow = tab?.gridProperties?.rowCount;
  if (!title || !maxRow) throw new Error("Could not find the source tab in the spreadsheet.");
  if (config.headerRow > maxRow) throw new Error(`Header row exceeds the ${maxRow} rows in ${title}.`);

  const layout = resultLayoutFor(id, tab.sheetId ?? null);
  const resultHeaderRow = layout ? layout.firstDataRow - 1 : config.headerRow;
  // startHeader must reach row 1 so we can read the group-label row for model-name validation.
  const startHeader = layout ? 1 : Math.min(config.headerRow, resultHeaderRow);
  const endHeader = Math.max(config.headerRow, resultHeaderRow);
  const range = `${quotedTab(title)}!${startHeader}:${endHeader}`;
  const header = await api.spreadsheets.values.get({ spreadsheetId: id, range });
  if (layout) validateResultHeaders(layout,
    header.data.values?.[layout.firstDataRow - 4 - startHeader + 1] ?? [],  // row 1 = group labels
    header.data.values?.[resultHeaderRow - startHeader] ?? [],               // row 3 = col headers
  );
  return promptSource(title, header.data.values?.[config.headerRow - startHeader] ?? [], config, async (index, start, last) => {
    const column = columnLetter(index);
    const range = `${quotedTab(title)}!${column}${start}:${column}${last ?? ""}`;
    const data = await api.spreadsheets.values.get({ spreadsheetId: id, range });
    return (data.data.values ?? []).map(([value]) => value);
  }, { maxRow, layout });
}

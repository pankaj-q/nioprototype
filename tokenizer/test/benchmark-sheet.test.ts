import { expect, test } from "bun:test";
import type { sheets_v4 } from "@googleapis/sheets";
import { clipboardCommand } from "../src/benchmark-results";
import { openPromptSheet } from "../src/benchmark-sheet";

const link = "https://docs.google.com/spreadsheets/d/1ARIK1-lqjBNYM70BF_gqBje3pI1IPngyfEGV2EEi2uo/edit#gid=742620296";
const config = { header: "Prompt", headerRow: 2 };

// New tab (gid 742620296): 3 header rows, 8 rows per prompt, 14-col model blocks.
// Columns: A=ID, B=Prompt, C=Type, D=Response#, then blocks at E(14), S(14), AG(14), AU(14), BI(14), BW(14).
// New tab (gid 742620296): 3 header rows, 8 rows per prompt, 11-col model blocks (no gap).
// Row 1 = group labels (e.g. "LFM 2.5 (Hritik)"), Row 2 = section/prompt headers, Row 3 = col headers.
// Blocks: E(4)=Base, P(15)=LFM 2.5, AA(26)=Llama 3.1, AL(37)=Mistral, AW(48)=Granite 4.2, BH(59)=LFM3 Omni.
function fixture(changeHeaders?: (headers: string[]) => void) {
  const WIDTH = 72;
  const row1 = Array<string>(WIDTH).fill(""); // group labels (row 1) — used for model-name validation
  const row2 = Array<string>(WIDTH).fill(""); // prompt header + section labels (row 2)
  const headers = Array<string>(WIDTH).fill(""); // col headers (row 3)
  row2[0] = "ID"; row2[1] = "Prompt"; row2[2] = "Type"; row2[3] = "Response #";
  // P=15, AA=26, AL=37, AW=48, BH=59
  const blocks: [number, string][] = [[15, "LFM 2.5"], [26, "llama 3.1"], [37, "Mistral"], [48, "Granite 4.2"], [59, "LFM 3omni"]];
  const fields = ["Response", "TTFT (ms)", "Rating", "Input Token", "Output Token",
    "Q (Quality)", "Baseline TTFT", "Normalized TTFT", "T (Latency)", "Difficulty", "Extra"];
  for (const [col, model] of blocks) {
    row1[col] = `${model} (Person)`;
    headers.splice(col, fields.length, ...fields);
  }
  changeHeaders?.(headers);
  const rows = Array.from({ length: 500 * 8 }, (_, index) => {
    const id = Math.floor(index / 8) + 1;
    return [id, `Prompt ${id}`];
  });
  return {
    spreadsheets: {
      get: async () => ({ data: { sheets: [{ properties: {
        title: "Benchmark", sheetId: 742620296, sheetType: "GRID", gridProperties: { rowCount: 4003 },
      } }] } }),
      values: {
        get: async ({ range }: { range: string }) => {
          if (range === "'Benchmark'!1:3") return { data: { values: [row1, row2, headers] } };
          if (range === "'Benchmark'!A4:A") return { data: { values: rows.map(([id]) => [id]) } };
          const match = range.match(/^'Benchmark'!B(\d+):B(\d+)$/);
          if (!match) throw new Error(`Unexpected range ${range}`);
          return { data: { values: rows.slice(Number(match[1]) - 4, Number(match[2]) - 3).map(([, text]) => [text]) } };
        },
      },
    },
  } as unknown as sheets_v4.Sheets;
}


test("bare prompt IDs exclude the three header rows without reducing the prompt count", async () => {
  const source = await openPromptSheet(fixture(), link, config);
  // 500 prompts × 8 rows = 4000 data rows starting at row 4
  const range = await source.readPrompts("1", "500");
  expect([range.first, range.last, range.prompts.length]).toEqual([4, 4003, 500 * 8]);
  expect(range.prompts[0]).toEqual({ row: 4, text: "Prompt 1" });
  expect(range.prompts.at(-1)).toEqual({ row: 4003, text: "Prompt 500" });
  expect(source.layout?.columns["LFM 2.5"]).toBe("P");
});

test("explicit Sheet cells still use physical row numbers", async () => {
  const source = await openPromptSheet(fixture(), link, config);
  const range = await source.readPrompts("B4", "B43");
  // rows 4-43 → 40 prompt rows (5 unique prompts × 8 runs)
  expect([range.first, range.last]).toEqual([4, 43]);
  expect(range.prompts.length).toBe(40);
  await expect(source.readPrompts("1", "B500")).rejects.toThrow("two prompt IDs or two Sheet cell addresses");
});

test("result column drift stops the benchmark before a misaligned paste", async () => {
  // headers[18] is the "Response" cell for LFM 2.5; moving it should fail validation
  await expect(openPromptSheet(fixture((headers) => { headers[15] = "Moved"; }), link, config))
    .rejects.toThrow("LFM 2.5 result headers at P3");
});

test("clipboard tools are selected on macOS, Linux, and Windows", () => {
  expect(clipboardCommand("darwin")?.file).toBe("pbcopy");
  expect(clipboardCommand("linux")).toEqual({ file: "xclip", args: ["-selection", "clipboard"] });
  const windows = clipboardCommand("win32");
  expect(windows?.file).toBe("powershell.exe");
  expect(windows?.args.at(-1)).toContain("[Console]::InputEncoding = [System.Text.UTF8Encoding]");
  expect(windows?.args.at(-1)).toContain("Set-Clipboard -Value ([Console]::In.ReadToEnd())");
});

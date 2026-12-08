# Ollama benchmark

Install the CLI dependencies with `npm run tokens:install` from the repo root. Set `SHEET_URL` and the exact installed `MODEL_IDS` in the constants at the top of `benchmark.ts`. A blank model ID skips that model.

If the Sheet link opens without signing in, leave `GOOGLE_CREDENTIALS_FILE` blank. The CLI downloads the selected tab as CSV. For a private Sheet, set `GOOGLE_CREDENTIALS_FILE` to the absolute path of a service account credentials file, enable the Google Sheets API, and give the service account Viewer access to the Sheet. [Google Sheets access](https://developers.google.com/chart/interactive/docs/spreadsheets#Authorization)

```bash
npm run tokens:benchmark
npm run tokens:benchmark -- --model "LFM 2.5"
npm run tokens:benchmark -- --copy
npm run tokens:benchmark -- --copy --model "LFM 2.5"
npm run tokens:benchmark -- --prompt "Why is the sky blue?"
```

On the configured Sheet, enter prompt IDs such as `1` and `500` to benchmark all 500 prompts, or two cell addresses such as `B4` and `B43`. Each prompt occupies eight consecutive rows in the results tab (one row per run); the CLI collapses them so each prompt is benchmarked once. The CLI saves each finished prompt to a local file under `tokenizer/.cache/ollama-benchmark/`. The single-prompt command saves a file too and prints the runs as JSON. It works without Google credentials.

The results tab has one row per run. Model blocks are 14 columns wide at `S` (LFM 2.5), `AG` (Llama 3.1), `AU` (Mistral 7B), `BI` (Granite 4.2) and `BW` (LFM3 Omni). For each run, `--copy` fills `Response`, `TTFT (ms)`, `Input Token` and `Output Token`, puts total latency in `Extra`, and leaves the evaluation columns blank for scoring. `--copy` uses Windows PowerShell, macOS `pbcopy` or Linux `xclip`; if none works it saves a `.tsv` file beside the results. The command prints the exact paste cell. Use `--model` to copy a single block, or copy adjacent blocks together. For an earlier run, add `--file /absolute/path/to/run.ndjson`.

The CLI sends eight independent chat requests per prompt and model, with `think: false` on every request, and a system prompt telling the model to answer directly. Hybrid models such as LFM 2.5 still wrap their reasoning in think tags inside the response content; the CLI keeps only the text after the closing tag and times TTFT from the first answer chunk. TTFT and latency are client wall time in milliseconds and can include Ollama queueing and model loading. Each failed run stays in its original slot with its error and any partial response.

Token counts come from the loaded model's tokenizer via `prompt_eval_count` and `eval_count` in Ollama's final event. Input counts include the model's chat formatting. The script uses the tokenizer attached to the exact installed tag or custom model ID. The published model files show the upstream tokenizer assets for these reference variants. [Ollama chat API](https://docs.ollama.com/api/chat)

| Reference variant | Publisher text tokenizer |
| --- | --- |
| LFM2.5 8B-A1B | [Liquid AI tokenizer.json](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/tokenizer.json) |
| Llama 3.1 8B Instruct | [Meta tokenizer.json](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/tokenizer.json) |
| Mistral 7B Instruct v0.3 | [Mistral tokenizer.model.v3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/tokenizer.model.v3) |
| Granite 4.2 8B | [IBM tokenizer.json](https://huggingface.co/ibm-granite/granite-4.2-8b/blob/main/tokenizer.json) |
| LFM3 Omni 2B | [Liquid AI tokenizer.json](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/main/tokenizer.json) |

| Optional field | Default or effect |
| --- | --- |
| `OLLAMA_URL` | `http://127.0.0.1:11434` |
| `OLLAMA_OPTIONS` | JSON string with Ollama generation options. Blank uses the installed model's settings. |
| `OLLAMA_TIMEOUT_MS` | `600000` per request |
| `PARALLEL_MODELS` | `2` |
| `SOURCE_TAB` | Overrides the tab name for a private Sheet using a credentials file. For links that open without signing in, use the URL of the tab you want. |
| `PROMPT_HEADER` | `Prompt` |
| `HEADER_ROW` | `1` |

## Difficulty score

`difficulty.ts` takes a prompt and prints its difficulty with every step of the calculation shown.

```bash
bun run difficulty "A store sells pens at \$1.50, \$2.00 and \$2.50. If a customer buys 4, 5 and 3 of each, what is the total?"
echo "Translate 'good morning' to French" | bun run difficulty
npm run difficulty -- "your prompt"     # from the repo root
```

### The formula

```
difficulty = Σ P(type | prompt) · base(type)  +  wₜ · (ln(1 + T) − T̄)  +  wₙ · (ln(1 + N) − N̄)
             └──── what kind of task ────┘     └── how long it is ──┘     └─ numbers to carry ─┘
```

| Symbol             | Meaning                                                                                   |
| ------------------ | ----------------------------------------------------------------------------------------- |
| `P(type │ prompt)` | Probability the prompt is math, code, translation, ... from a Naive Bayes word classifier |
| `base(type)`       | Difficulty of a typical-length prompt of that type                                        |
| `T`                | Prompt length in tokens, averaged across the six tokenizers used for calibration          |
| `N`                | Count of numbers in the prompt (`12`, `3.5`, `2/9`): each is a value the model must use    |
| `T̄`, `N̄`           | Dataset averages of `ln(1 + T)` and `ln(1 + N)`, so a typical prompt adds 0 for each      |
| `wₜ`, `wₙ`          | Weights fitted by least squares                                                           |

The output uses the dataset's own scale. It is a z-score: 0 is the average prompt, +1 is one standard deviation harder. Log terms are used because going from 5 to 50 tokens changes difficulty far more than going from 500 to 545.

**Step 1: task type.** Multinomial Naive Bayes, trained on the dataset's labelled types:
`P(type | prompt) ∝ P(type) · Π P(word | type)`, with Laplace smoothing `P(word | type) = (count + 1) / (words in type + vocabulary)`. Every number counts as one `<num>` word. The type term is the probability-weighted average of the bases, so an unsure guess sits between types instead of jumping.

**Step 2: length.** The difficulty scorer uses the mean count across the tokenizer sources in `src/token-counter.ts`, which match the calibration data.

**Step 3: numbers.** A regex counts the numeric values in the prompt.

### Fitted weights (2,750 prompts)

`wₜ = 0.578`, `wₙ = 0.585`, `T̄ = 3.190`, `N̄ = 0.718`.

| Type | base | | Type | base |
| --- | --- | --- | --- | --- |
| arts | −1.05 | | language | −0.42 |
| geography | −0.94 | | science | −0.19 |
| general | −0.82 | | writing | +0.17 |
| translation | −0.81 | | math | +0.45 |
| history | −0.68 | | reasoning | +0.85 |
| literature | −0.63 | | code | +1.23 |

Tiers are the dataset's thirds: easy below −0.75, medium up to 0.74, hard from 0.74.

### How well it matches the dataset

The formula is fitted on 80% of the prompts and tested on the 20% it never saw (every prompt whose id is a multiple of 5):

| | R² | Mean error | Type guessed right | Tier right |
| --- | --- | --- | --- | --- |
| Held-out 20% | 0.907 | ±0.19 | 89.1% | 83.8% |

R² 0.907 means the three terms explain about 91% of the variation in the dataset's difficulty column. With the true type label instead of the guessed one it reaches about 0.96, so most of the remaining error comes from type guesses.

### Worked example

`What is the derivative of x^3 * sin(x)?`

1. Type: math 87%, general 13%, so `0.87·0.454 + 0.13·(−0.818) + … = 0.292`
2. Length: token counts 18, 12, 12, 12, 12, 12, so `T = 13.0`, giving `0.578 × (ln 14 − 3.190) = −0.319`
3. Numbers: `N = 1` (the `3`), giving `0.585 × (ln 2 − 0.718) = −0.015`

`difficulty = 0.292 − 0.319 − 0.015 = −0.04`, harder than 44% of the dataset, so the tier is **medium**.

### Retraining

```bash
bun run calibrate
```

This reads `data/difficulty-dataset.csv` (`id,prompt,type,difficulty`, exported from the dataset spreadsheet), fits everything above, prints the weights and accuracy table, and writes `model/difficulty-model.json`. Rerun it whenever the dataset changes.

### Recomputed dataset

```bash
bun run recompute
```

This writes `data/difficulty-recomputed.csv`, which holds every prompt's difficulty as calculated by the formula (column `difficulty`), with the old label kept in `original_difficulty`. Each value is exactly what `bun run difficulty` prints for that prompt, and `test/recomputed.test.ts` checks all 2,750 rows.

### Limits

- It only reads the prompt. It cannot tell that a short prompt hides a hard problem unless its words resemble hard prompts in the dataset.
- Types with few examples (code: 9, reasoning: 21) have less reliable bases than math (1,631).
- Symbolic math such as calculus is rare in the dataset next to arithmetic word problems, so such prompts can score lower than they should.

## Layout

```
benchmark.ts           local Ollama benchmark for Sheet ranges or one prompt
difficulty.ts          prompt difficulty CLI, prints each step of the formula
calibrate.ts           fits the difficulty formula to the dataset
src/difficulty.ts      features, fitting, scoring and model file parsing
src/naive-bayes.ts     task type classifier
src/least-squares.ts   linear least squares solver
src/dataset.ts         CSV parser for the labelled dataset
data/                  labelled prompts used for fitting
model/                 fitted difficulty model
src/token-counter.ts   tokenizer sources and counting for difficulty calibration
test/                  Bun tests, including recorded calibration counts
vendor/ai-tokenizer/   offline codec used by difficulty calibration
```

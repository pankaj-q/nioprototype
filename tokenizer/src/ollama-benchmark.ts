export const RUNS = 8;

export type BenchmarkModel = { label: string; id: string };

export function selectModels(models: BenchmarkModel[], name?: string): BenchmarkModel[] {
  if (name === undefined) return models;
  const value = name.trim();
  const matches = models.filter(({ label, id }) => label.toLowerCase() === value.toLowerCase() || id === value);
  if (!matches.length) throw new Error(`No model matches "${name}". Choose ${models.map(({ label }) => label).join(", ")}.`);
  if (matches.length > 1) throw new Error("Use the model's display name to select one model.");
  return matches;
}

export type OllamaConfig = {
  baseUrl: string;
  models: BenchmarkModel[];
  parallelism: number;
  timeoutMs: number;
  options?: Record<string, unknown>;
};

export type BenchmarkRun = {
  response: string;
  ttftMs: number | null;
  latencyMs: number | null;
  inputTokens: number | null;
  outputTokens: number | null;
  issue: string | null;
};

type ChatEvent = {
  error?: string;
  message?: { content?: string; thinking?: string };
  done?: boolean;
  prompt_eval_count?: number;
  eval_count?: number;
};

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function post(config: OllamaConfig, endpoint: string, body: object, timeoutMs = config.timeoutMs) {
  const response = await fetch(`${config.baseUrl}/api/${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
    redirect: "error",
  });
  if (!response.ok) {
    throw new Error(`Ollama /api/${endpoint} returned HTTP ${response.status}. ${await response.text()}`);
  }
  return response;
}

export async function checkModels(config: OllamaConfig) {
  for (const { id } of config.models) {
    try {
      const response = await post(config, "show", { model: id }, Math.min(15_000, config.timeoutMs));
      const model = (await response.json()) as { remote_host?: string; remote_model?: string };
      if (model.remote_host || model.remote_model || /(?:-cloud|:cloud)$/.test(id)) {
        throw new Error("Use a model installed for local inference.");
      }
    } catch (error) {
      throw new Error(`Cannot use ${id} at ${config.baseUrl}. ${errorMessage(error)}`);
    }
  }
}

async function* chatEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<ChatEvent> {
  const decoder = new TextDecoder();
  let pending = "";
  for await (const chunk of body) {
    const lines = (pending + decoder.decode(chunk, { stream: true })).split("\n");
    pending = lines.pop() ?? "";
    for (const line of lines) {
      if (line.trim()) yield JSON.parse(line) as ChatEvent;
    }
  }
  pending += decoder.decode();
  if (pending.trim()) yield JSON.parse(pending) as ChatEvent;
}

function tokenCount(value: number | undefined): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

async function runChat(config: OllamaConfig, model: string, prompt: string): Promise<BenchmarkRun> {
  const run: BenchmarkRun = {
    response: "",
    ttftMs: null,
    latencyMs: null,
    inputTokens: null,
    outputTokens: null,
    issue: null,
  };
  let raw = "";
  let firstChunkMs: number | null = null;
  let answerFrom = -1;
  let firstAnswerChunkMs: number | null = null;
  const THINK_OPEN = "<" + "think>";
  const THINK_CLOSE = "</" + "think>";
  const start = performance.now();
  const elapsed = () => Math.round((performance.now() - start) * 100) / 100;

  try {
    const response = await post(config, "chat", {
      model,
      messages: [
        { role: "system", content: "Answer the user directly. Do not show your reasoning or chain of thought." },
        { role: "user", content: prompt },
      ],
      stream: true,
      think: false,
      options: config.options,
    });
    if (!response.body) throw new Error("Ollama returned no stream.");

    for await (const event of chatEvents(response.body)) {
      if (event.error) throw new Error(event.error);
      if (event.message?.content) {
        if (firstChunkMs === null) firstChunkMs = elapsed();
        raw += event.message.content;
        if (answerFrom < 0) {
          const close = raw.indexOf(THINK_CLOSE);
          if (close >= 0) answerFrom = close + THINK_CLOSE.length;
        }
        if (answerFrom >= 0 && raw.length > answerFrom && firstAnswerChunkMs === null) {
          firstAnswerChunkMs = elapsed();
        }
      }
      if (event.done !== true) continue;

      run.latencyMs = elapsed();
      run.inputTokens = tokenCount(event.prompt_eval_count);
      run.outputTokens = tokenCount(event.eval_count);
      // Hybrid models such as LFM 2.5 ignore think=false and wrap reasoning in
      // THINK_OPEN..THINK_CLOSE inside content. Keep only the text after the closing
      // tag, and time TTFT from the first chunk that carried answer text.
      const close = raw.lastIndexOf(THINK_CLOSE);
      if (close >= 0) {
        run.response = raw.slice(close + THINK_CLOSE.length).trim();
        run.ttftMs = firstAnswerChunkMs;
      } else {
        run.response = raw.trim();
        run.ttftMs = firstChunkMs;
      }
      if (run.response.startsWith(THINK_OPEN)) run.response = "";
      const issues = [];
      if (run.ttftMs === null || !run.response) issues.push("Ollama returned no response text.");
      if (run.inputTokens === null || run.outputTokens === null) issues.push("Ollama omitted token counts.");
      run.issue = issues.join(" ") || null;
      return run;
    }
    throw new Error("Ollama closed the stream before the final event.");
  } catch (error) {
    run.issue = errorMessage(error);
    return run;
  }
}

export async function benchmarkPrompt(config: OllamaConfig, prompt: string) {
  const results: { model: BenchmarkModel; runs: BenchmarkRun[] }[] = [];
  for (let offset = 0; offset < config.models.length; offset += config.parallelism) {
    const models = config.models.slice(offset, offset + config.parallelism);
    const group = await Promise.all(models.map(async (model) => {
      const runs: BenchmarkRun[] = [];
      for (let index = 0; index < RUNS; index += 1) {
        runs.push(await runChat(config, model.id, prompt));
      }
      return { model, runs };
    }));
    results.push(...group);
  }
  return results;
}

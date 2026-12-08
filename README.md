# NIO prototype

One chat screen that demos NIO. Cost, latency and quality numbers are simulated; the rating and the answer come from a live model.

- Type or pick a prompt. NIO rates it easy, medium or hard, routes it to a worker, and compares tokens, cost and latency against one big model.
- Type `/` to run a test inside the chat: `/burst`, `/surge`, `/crash`, `/node`, `/rollout`, `/policies`.


## Commands

```bash
npm install
npm run dev
npm run typecheck
npm run lint
npm test
```

## Live routing

Requests go through the Vite dev server so the key never reaches the browser. Put `OPENROUTER_API_KEY=...` in `.env`, then `npm run dev`.

- `POST /api/classify { prompt }` asks the router model for `{ tier, confidence }`.
- `POST /api/answer { prompt, tier }` streams the answer for that tier.

One model (`nvidia/nemotron-3-ultra-550b-a55b:free`) answers every tier. The UI labels each tier with a different worker — GLM-5.3 for easy, GPT-6 Luna for medium, GPT-6.1 Sol for hard — to show the routing, not a different backend. Their prices are the current OpenRouter list prices; Claude Opus 5.5 is the single-model baseline every tier is compared against.

## Ollama benchmark CLI

`tokenizer/` benchmarks LFM 2.5, Llama 3.1, Mistral 7B, Granite 4.2 and LFM3 Omni through local Ollama. It records eight responses per prompt and model with token counts, time to first token and total latency. It needs [Bun](https://bun.sh).

```bash
npm run tokens:install    # once
npm run tokens            # select a range in the configured Sheet
npm run tokens -- --copy  # copy the saved results for pasting
```

See [tokenizer/README.md](tokenizer/README.md) for configuration and Sheet columns.

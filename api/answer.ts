import { createApiHandler } from "../server/openrouter";

/** POST /api/answer `{ prompt, tier }` -> streamed plain text. Vercel serverless entry point. */
export default createApiHandler("answer");

/** The answer streams token by token, which can take longer than the default function timeout. */
export const config = { maxDuration: 60 };

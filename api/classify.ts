import { createApiHandler } from "../server/openrouter";

/** POST /api/classify `{ prompt }` -> `{ tier, confidence }`. Vercel serverless entry point. */
export default createApiHandler("classify");

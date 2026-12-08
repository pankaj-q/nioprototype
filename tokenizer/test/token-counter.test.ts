import { describe, expect, test } from "bun:test";
import fixture from "./fixtures/claude-count-tokens.json";
import { codec } from "../vendor/ai-tokenizer/encoding/claude_v5";

// Fixture: real /v1/messages/count_tokens results for claude-opus-5-5, copied
// from coder/ai-tokenizer. Each count includes a fixed per-message frame.
describe("Calibration codec", () => {
  const { frame } = fixture.encodings.claude_v5;

  for (const c of fixture.cases) {
    test(c.name, () => {
      expect(codec.encode(c.text).length).toBe(c.input_tokens.claude_v5 - frame);
    });
  }
});

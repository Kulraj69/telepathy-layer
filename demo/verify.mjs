// Checks the browser decoder against the probabilities Python computed for the same
// trials. If this passes, the page is decoding for real, not replaying a number.
import { readFileSync } from "node:fs";
import { buildFrame, decodeTrial, evaluate, hex, parseFrame } from "./codec.js";

const payload = JSON.parse(readFileSync(new URL("./data/demo.json", import.meta.url)));
let worst = 0;
for (const trial of payload.trials) {
  const { pLeft } = decodeTrial(payload.models[trial.model], trial.features);
  worst = Math.max(worst, Math.abs(pLeft - trial.proba_left));
}
const stats = evaluate(payload);
const frame = buildFrame({ seq: 0, symbol: 1, confidence: 0.83, tsMs: 1700000000000 });
const parsed = parseFrame(frame);
const corrupted = Uint8Array.from(frame);
corrupted[6] ^= 0x01;

const out = {
  max_probability_gap_vs_python: worst,
  browser_accuracy: stats.accuracy,
  python_accuracy: payload.stats.accuracy,
  confusion: stats.confusion,
  frame_hex: hex(frame),
  roundtrip_ok: parsed.ok && parsed.symbol === 1 && Math.abs(parsed.confidence - 0.83) < 1e-9,
  corrupt_frame_rejected: parseFrame(corrupted).ok === false,
};
console.log(JSON.stringify(out, null, 2));
if (worst > 1e-4) { console.error("decoder mismatch"); process.exit(1); }
if (Math.abs(stats.accuracy - payload.stats.accuracy) > 1e-12) { console.error("accuracy mismatch"); process.exit(1); }
if (!out.roundtrip_ok || !out.corrupt_frame_rejected) { console.error("codec failed"); process.exit(1); }

// Wire format and decoder, in the browser, from the same numbers Python used.
// Frame (22 bytes, big endian): magic 4s | seq u32 | symbol u8 | conf u8 | ts u64 | crc u32

export const MAGIC = [0x54, 0x50, 0x4c, 0x31]; // "TPL1"
export const FRAME_SIZE = 22;

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function buildFrame({ seq, symbol, confidence, tsMs }) {
  const buf = new Uint8Array(FRAME_SIZE);
  const dv = new DataView(buf.buffer);
  buf.set(MAGIC, 0);
  dv.setUint32(4, seq >>> 0);
  buf[8] = symbol & 0xff;
  buf[9] = Math.max(0, Math.min(100, Math.round(confidence * 100)));
  const ms = Math.floor(tsMs);
  dv.setUint32(10, Math.floor(ms / 4294967296));
  dv.setUint32(14, ms >>> 0);
  dv.setUint32(18, crc32(buf.subarray(0, 18)));
  return buf;
}

export function parseFrame(buf) {
  if (buf.length !== FRAME_SIZE) return { ok: false, reason: "bad length" };
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const payload = buf.subarray(0, 18);
  const crc = dv.getUint32(18);
  if (crc32(payload) !== crc) return { ok: false, reason: "crc mismatch" };
  for (let i = 0; i < 4; i++) if (buf[i] !== MAGIC[i]) return { ok: false, reason: "bad magic" };
  const symbol = buf[8];
  if (symbol !== 0 && symbol !== 1) return { ok: false, reason: "unknown symbol" };
  const conf = buf[9];
  if (conf > 100) return { ok: false, reason: "bad confidence" };
  const tsMs = dv.getUint32(10) * 4294967296 + dv.getUint32(14);
  return { ok: true, seq: dv.getUint32(4), symbol, confidence: conf / 100, tsMs };
}

export function hex(buf) {
  return Array.from(buf, (b) => b.toString(16).padStart(2, "0")).join(" ");
}

// Same decision the Python decoder makes: standardise, project on the LDA
// discriminant, then sigmoid over the two class scores (+z for right, -z for left).
export function decodeTrial(model, features) {
  let s = model.intercept;
  for (let i = 0; i < features.length; i++) {
    s += (model.coef[i] * (features[i] - model.scaler_mean[i])) / model.scaler_scale[i];
  }
  const pRight = 1 / (1 + Math.exp(-2 * s));
  return { pLeft: 1 - pRight, pRight, score: s };
}

export function evaluate(payload) {
  let correct = 0;
  const confusion = [
    [0, 0],
    [0, 0],
  ];
  for (const trial of payload.trials) {
    const model = payload.models[trial.model];
    const { pLeft } = decodeTrial(model, trial.features);
    const pred = pLeft >= 0.5 ? 0 : 1;
    confusion[trial.true][pred] += 1;
    if (pred === trial.true) correct += 1;
  }
  return { n: payload.trials.length, correct, accuracy: correct / payload.trials.length, confusion };
}

import { buildFrame, decodeTrial, evaluate, hex, parseFrame } from "./codec.js";

const $ = (id) => document.getElementById(id);
const data = await (await fetch("data/demo.json")).json();
let cursor = 0;
let last = null;

const pct = (x) => `${(x * 100).toFixed(1)}%`;
const name = (s) => (s === 0 ? "left hand" : "right hand");

function drawWave(trial) {
  const c = $("wave");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  const series = [
    { d: trial.wave_c3, color: "#4da3ff" },
    { d: trial.wave_c4, color: "#ff9f4d" },
  ];
  const all = series.flatMap((s) => s.d);
  const max = Math.max(...all.map(Math.abs)) || 1;
  series.forEach((s, k) => {
    ctx.beginPath();
    s.d.forEach((v, i) => {
      const x = (i / (s.d.length - 1)) * w;
      const y = h / 2 + (k === 0 ? -1 : 1) * 0 + (-v / max) * (h * 0.36) + (k === 0 ? -h * 0.22 : h * 0.22);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  });
  ctx.fillStyle = "#8b97a5";
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.fillText("C3", 6, 14);
  ctx.fillText("C4", 6, h - 6);
}

function power(trial) {
  // RMS of the displayed window, as a rough readout of mu/beta power per side.
  const rms = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
  return { c3: rms(trial.wave_c3), c4: rms(trial.wave_c4) };
}

function renderFrame(bytes, meta) {
  $("bytes").textContent = hex(bytes);
  $("wiremeta").textContent = meta;
}

function send(flipBit) {
  const trial = data.trials[cursor % data.trials.length];
  const model = data.models[trial.model];
  const { pLeft } = decodeTrial(model, trial.features);
  const symbol = pLeft >= 0.5 ? 0 : 1;
  const confidence = symbol === 0 ? pLeft : 1 - pLeft;
  const frame = buildFrame({ seq: cursor, symbol, confidence, tsMs: Date.now() });
  let wire = Uint8Array.from(frame);
  let corrupted = false;
  if (flipBit) {
    wire[6] ^= 0x01;
    corrupted = true;
  }

  $("enc-sub").textContent = `subject ${data.subject}, trial ${cursor + 1} of ${data.trials.length} (model ${trial.model}, trained on run ${model.trained_on_run})`;
  drawWave(trial);
  const pw = power(trial);
  $("c3p").textContent = pw.c3.toFixed(4);
  $("c4p").textContent = pw.c4.toFixed(4);
  $("pred").textContent = name(symbol);
  $("pred").className = `v big ${symbol === 0 ? "left" : "right"}`;
  $("conf").textContent = pct(confidence);

  renderFrame(wire, corrupted
    ? "one bit in byte 6 was flipped on the wire before it arrived"
    : `frame ${cursor} on the wire: ${wire.length} bytes`);

  const parsed = parseFrame(wire);
  if (!parsed.ok) {
    $("valid").textContent = `rejected (${parsed.reason})`;
    $("valid").className = "v bad";
    $("seq").textContent = "—";
    $("recv").textContent = "no symbol";
    $("recv").className = "v big";
    $("rconf").textContent = "—";
    $("outcome").textContent = "the receiver drops it rather than guess";
    $("outcome").className = "v bad";
  } else {
    $("valid").textContent = "CRC-32 ok";
    $("valid").className = "v ok";
    $("seq").textContent = parsed.seq;
    $("recv").textContent = name(parsed.symbol);
    $("recv").className = `v big ${parsed.symbol === 0 ? "left" : "right"}`;
    $("rconf").textContent = pct(parsed.confidence);
    const hit = parsed.symbol === trial.true;
    $("outcome").textContent = hit ? "correct" : "wrong";
    $("outcome").className = `v ${hit ? "ok" : "bad"}`;
  }
  $("truth").textContent = name(trial.true);
  $("progress").textContent = `trial ${cursor + 1} / ${data.trials.length}`;
  cursor = (cursor + 1) % data.trials.length;
  last = { trial, pLeft };
}

function renderHeadline() {
  const h = data.headline || {};
  const rows = [];
  const add = (label, value, note = "") => {
    if (value === undefined || value === null || Number.isNaN(value)) return;
    rows.push(`<tr><td>${label}</td><td class="num">${value}</td><td class="k">${note}</td></tr>`);
  };
  if (h.within_subject) {
    add("within-subject 5-fold accuracy", pct(h.within_subject.tangent_lda.mean),
      `sd ${pct(h.within_subject.tangent_lda.sd)} across ${h.subjects} subjects`);
    add("baseline: CSP + LDA", pct(h.within_subject.csp_lda.mean), "same trials, older decoder");
    add("baseline: band power + LDA", pct(h.within_subject.bandpower_lda.mean), "same trials");
  }
  if (h.cross_run && h.cross_run.tangent_lda) add("across sessions (train run 7, use run 8, and back)", pct(h.cross_run.tangent_lda.mean), "no recalibration");
  if (h.leave_one_subject_out && h.leave_one_subject_out.tangent_lda) add("someone the decoder never met", pct(h.leave_one_subject_out.tangent_lda.mean), "leave-one-subject-out");
  if (h.information_transfer && h.information_transfer.bits_per_symbol !== undefined) {
    add("bits per decision", h.information_transfer.bits_per_symbol.toFixed(4), "Wolpaw information transfer");
    const bpm = h.information_transfer.deployed_3s_window && h.information_transfer.deployed_3s_window.bits_per_minute;
    if (bpm !== undefined) add("bits per minute (3 s window + 1 s turnaround)", bpm.toFixed(2), "two symbols");
  }
  add("trials behind these numbers", h.trials ?? "—", "recorded EEG, not simulated");
  $("headline").innerHTML = `<tr><th>measure</th><th>value</th><th>note</th></tr>` + rows.join("");
}

$("send").onclick = () => send(false);
$("corrupt").onclick = () => send(true);
$("all").onclick = () => {
  const stats = evaluate(data);
  $("progress").textContent = `all ${stats.n} decoded in the browser: ${pct(stats.accuracy)} correct`;
  $("bytes").textContent = `confusion [[left→left ${stats.confusion[0][0]}, left→right ${stats.confusion[0][1]}], [right→left ${stats.confusion[1][0]}, right→right ${stats.confusion[1][1]}]]`;
  $("wiremeta").textContent = "every trial decoded by the model that never saw its run";
};

renderHeadline();
send(false);

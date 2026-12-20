# telepathy-layer

A measured brain-to-brain channel: one person's imagined hand movement is decoded from
their EEG, packed into a 22-byte frame, sent over a socket, and reconstructed on the
other side.

No simulated signals. The EEG is the public **PhysioNet EEG Motor Movement/Imagery
Dataset** (doi:10.13026/C28G6P), runs 7 and 8: 64 channels at 160 Hz, where the subject
is shown a target on the left or right and *imagines* opening and closing that fist for
about four seconds. T1 marks left-fist imagery, T2 right-fist imagery.

**Live demo:** https://kulraj69.github.io/telepathy-layer/

## What it actually measures

15 subjects, 450 recorded trials, imagined left vs right fist, 0.5-3.5 s after the cue,
17 sensorimotor channels (Fc3, Fc1, Fcz, Fc2, Fc4, C5, C3, C1, Cz, C2, C4, C6, Cp3, Cp1,
Cpz, Cp2, Cp4). Chance is 50%.

| measure | result |
| --- | --- |
| within-subject, 5-fold cross-validation (filter-bank Riemannian + LDA) | **63.3%** (sd 21.9 across subjects) |
| same trials, CSP + LDA | 57.8% (sd 20.7) |
| same trials, log band power + LDA | 54.4% (sd 14.9) |
| across sessions: train on run 7, use on run 8, and the reverse | 59.3% (30 folds) |
| information transfer at 63.3% | 0.024 bits/decision |
| rate with a 3 s decision window + 1 s turnaround | 0.36 bits/min |
| rate at the dataset's own pacing (8.3 s per trial) | 0.17 bits/min |

Full numbers, including per-subject and per-fold results, are in
[`results/results.json`](results/results.json).

The distribution matters as much as the mean. Some subjects reach 90-100%, others sit at
chance or below; the standard deviation is nearly as large as the distance from chance to
the mean. That is what this kind of decoding looks like on 60 trials per person.

## What the channel is, and is not

It is a **two-symbol** channel: left hand or right hand. At 63% accuracy a decision carries
0.024 bits, so the honest rate is a handful of discrete intents per minute, not sentences,
and only after a calibration session with that person's own EEG.

The classifier runs where the signal is (on the sender's side); the "telepathy" part is the
symbolic link. This is not reading minds over the internet, and the README would be lying if
it said the receiver's device does the neural decoding.

## How it works

```
EEG epoch (17 ch x 481 samples, 0.5-3.5 s)
  -> five 4 Hz band-pass filters (8-12, 12-16, 16-20, 20-24, 24-30 Hz)
  -> per band: spatial covariance matrix (17x17)
  -> per band: Riemannian tangent-space projection at the training mean
  -> 765 features -> standardise -> shrinkage LDA
  -> probability of "left" -> Intent(symbol, confidence)
  -> 22-byte frame -> TCP relay -> receiver
  -> frame validated (magic + CRC-32) -> symbol
```

Covariance matrices live on the SPD manifold, and the tangent-space projection turns them
into vectors a linear classifier can use without the channel-selection guesswork plain CSP
needs on 60-trial datasets. That is worth about six points of accuracy here.

### The wire format

```
magic  4s   "TPL1"
seq    u32  monotonic sequence number
symbol u8   0 = left, 1 = right
conf   u8   confidence in percent
ts     u64  sender clock, ms since epoch
crc    u32  CRC-32 over the 18 bytes above
```

22 bytes per intent. A frame that fails the CRC is **dropped**, never guessed at, so a
corrupted link loses symbols instead of inventing them. There is a test for exactly that.

## Run it

```bash
python3 -m pip install -r requirements.txt

# 1. download the real EEG (about 75 MB for 15 subjects, runs 7 and 8)
python3 scripts/fetch_data.py --subjects 1-15

# 2. train and measure (writes results/results.json)
python3 scripts/train_eval.py --stage cv
python3 scripts/train_eval.py --stage loso      # leave-one-subject-out, slower

# 3. two clients over a real socket: relay + receiver + sender
python3 scripts/relay.py --port 47811 &
python3 scripts/receive.py --port 47811 --expect 30 --out /tmp/received.jsonl &
python3 scripts/send.py --port 47811 --payload /tmp/payload.json

# or all of it in one process, with the numbers printed at the end
python3 scripts/e2e.py --subject 10

# 4. tests
python3 -m pytest -q tests/
```

`scripts/e2e.py` trains on one run, streams every trial of the other run through the relay,
and compares what the receiver decoded against what the subject actually imagined:

```
{"trials": 15, "frames_sent": 15, "frames_received": 15, "lost_frames": 0,
 "wire_accuracy": 1.0, "end_to_end_accuracy": 0.533, "bytes_per_frame": 22}
```

`wire_accuracy` is 1.0 because the link itself is lossless; `end_to_end_accuracy` is the
decoder's accuracy on that subject, which is the number that matters.

## The web demo

`demo/` is a static page that decodes real held-out trials **in the browser**. It ships the
per-trial Riemannian features computed from the recording plus the LDA weights, rebuilds the
frame byte by byte, and runs the CRC check. `node demo/verify.mjs` proves the browser's
decisions match Python's on all 30 trials (probabilities agree to 1e-5, which is the rounding
in the exported features; accuracy and confusion matrix agree exactly).

## Honest limits

- Two classes, imagined movement. Not words, not images, not a general-purpose channel.
- One decoder per person. Leave-one-subject-out transfer is measured in
  `results/results.json`; it is close to chance, which is the expected result for motor
  imagery.
- Accuracy varies enormously between people (30% to 100% in this sample of 15).
- The dataset is a lab protocol with clean, cued trials. Consumer EEG in a noisy room would
  be worse.

## Layout

```
telepathy/       data loading, features, decoders, wire codec, TCP relay/clients
scripts/         fetch_data, train_eval, e2e, relay, send, receive, build_demo
tests/           14 tests: codec, channel, decoders, end-to-end over a real socket
demo/            static demo page + browser decoder + parity check
results/         measured numbers
```

## Citation

Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet.
https://doi.org/10.13026/C28G6P

MIT licensed.

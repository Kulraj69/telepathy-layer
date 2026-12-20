#!/usr/bin/env python3
"""End-to-end: real EEG trial -> decoder -> frame -> TCP relay -> receiver -> intent.

This is the honest version of the two-client path. Nothing here is a mockup:
the probabilities come from a decoder trained on recorded EEG, the frames go over
a real socket through a real relay, and the receiver's decoded symbols are
compared against the labels the subject actually saw.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from telepathy.channel import Relay                                   # noqa: E402
from telepathy.models import TangentLDA                                # noqa: E402


def load_cache(path: Path):
    z = np.load(path, allow_pickle=True)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache.npz"))
    ap.add_argument("--subject", type=int, default=10)
    ap.add_argument("--train-run", type=int, default=7)
    ap.add_argument("--test-run", type=int, default=8)
    ap.add_argument("--bitflip", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    args = ap.parse_args()

    z = load_cache(Path(args.cache))
    key = f"Xb{args.subject}"
    Xb, y, runs = z[key], z[f"y{args.subject}"], z[f"runs{args.subject}"]
    tr, te = runs == args.train_run, runs == args.test_run
    model = TangentLDA().fit(Xb[tr], y[tr])
    proba = model.predict_proba(Xb[te])
    probs_left = proba[:, 0]
    truth = y[te]

    payload = {"subject": args.subject, "train_run": args.train_run,
               "test_run": args.test_run, "probabilities_left": probs_left.tolist(),
               "truth": truth.tolist()}
    tmp = Path(tempfile.mkdtemp()) / "payload.json"
    tmp.write_text(json.dumps(payload))
    recv_out = tmp.with_name("received.jsonl")

    t0 = time.time()
    with Relay() as relay:
        recv = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "receive.py"),
                                 "--port", str(relay.port), "--expect", str(len(truth)),
                                 "--out", str(recv_out)])
        time.sleep(0.4)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "send.py"),
                        "--port", str(relay.port), "--payload", str(tmp),
                        "--bitflip", str(args.bitflip), "--drop", str(args.drop)],
                       check=True, capture_output=True)
        recv.wait(timeout=30)

    received = [json.loads(line) for line in recv_out.read_text().splitlines() if line.strip()]
    decoded = np.array([r["symbol"] for r in received], dtype=int)
    sent_labels = np.array([0 if p >= 0.5 else 1 for p in probs_left])
    n = min(len(decoded), len(truth))
    summary = {
        "subject": args.subject,
        "trials": int(len(truth)),
        "frames_sent": int(len(truth)),
        "frames_received": int(len(received)),
        "lost_frames": int(len(truth) - len(received)),
        "bitflip_prob": args.bitflip,
        "drop_prob": args.drop,
        "wire_accuracy": float(accuracy_score(sent_labels[:n], decoded[:n])) if n else 0.0,
        "end_to_end_accuracy": float(accuracy_score(truth[:n], decoded[:n])) if n else 0.0,
        "decoder_accuracy_on_these_trials": float(accuracy_score(truth, sent_labels)),
        "seconds": round(time.time() - t0, 2),
        "bytes_per_frame": 22,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

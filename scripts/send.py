#!/usr/bin/env python3
"""Sender client: decodes EEG trials and streams the intents as frames."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telepathy.channel import LossyChannel, Sender
from telepathy.codec import encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--payload", required=True, help="JSON with per-trial probabilities")
    ap.add_argument("--bitflip", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    payload = json.loads(Path(args.payload).read_text())
    probs = payload["probabilities_left"]
    channel = LossyChannel(args.drop, args.bitflip, seed=args.seed)
    frames = [encode(p, seq=i).to_frame() for i, p in enumerate(probs)]
    frames = channel.apply(frames)
    with Sender(args.host, args.port) as tx:
        for frame in frames:
            tx.sock.sendall(frame)
    print(json.dumps({"sent_frames": len(frames), "trials": len(probs),
                      "bitflip": args.bitflip, "drop": args.drop}))


if __name__ == "__main__":
    main()

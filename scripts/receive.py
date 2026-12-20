#!/usr/bin/env python3
"""Receiver client: listens on the relay, decodes frames, writes one JSON line each."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telepathy.channel import Receiver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--expect", type=int, default=0, help="stop after this many intents")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = open(args.out, "w") if args.out else sys.stdout
    with Receiver(args.host, args.port) as rx:
        got = 0
        while True:
            batch = rx.recv(max(1, args.expect - got) if args.expect else 1, timeout=20)
            for intent in batch:
                out.write(json.dumps({"seq": intent.seq, "symbol": intent.symbol,
                                      "label": intent.label, "confidence": intent.confidence,
                                      "ts_ms": intent.ts_ms}) + "\n")
                out.flush()
                got += 1
            if args.expect and got >= args.expect:
                break
            if not batch and got == 0:
                time.sleep(0.05)
    if args.out:
        out.close()


if __name__ == "__main__":
    main()

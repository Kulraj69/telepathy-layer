#!/usr/bin/env python3
"""Run the relay on its own, so two separate processes can talk through it."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telepathy.channel import Relay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47811)
    args = ap.parse_args()
    with Relay(args.host, args.port) as relay:
        print(f"relay listening on {relay.host}:{relay.port}", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

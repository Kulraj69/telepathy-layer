#!/usr/bin/env python3
"""Download the real EEG this project decodes: PhysioNet EEGMMIDB, runs 7 and 8.

Runs 7 and 8 are the imagined left/right fist runs. T1 = left fist, T2 = right
fist, per the dataset's own description (doi:10.13026/C28G6P). Public, no login.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/eegmmidb/1.0.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-15")
    ap.add_argument("--runs", default="7,8")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    args = ap.parse_args()

    lo, _, hi = args.subjects.partition("-")
    subjects = list(range(int(lo), int(hi or lo) + 1))
    runs = [int(r) for r in args.runs.split(",")]
    root = Path(args.out)
    for s in subjects:
        d = root / f"S{s:03d}"
        d.mkdir(parents=True, exist_ok=True)
        for r in runs:
            dest = d / f"S{s:03d}R{r:02d}.edf"
            if dest.exists() and dest.stat().st_size > 1_000_000:
                continue
            url = f"{BASE}/S{s:03d}/S{s:03d}R{r:02d}.edf"
            print(f"fetching {url}", flush=True)
            urllib.request.urlretrieve(url, dest)
    print(f"done: {len(subjects)} subjects, runs {runs}, under {root}")


if __name__ == "__main__":
    main()

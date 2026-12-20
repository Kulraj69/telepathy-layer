"""Load the PhysioNet EEG Motor Movement/Imagery dataset (real, public EEG).

Dataset: Schalk, G. (2009). EEG Motor Movement/Imagery Dataset v1.0.0. PhysioNet.
https://doi.org/10.13026/C28G6P

Runs 7 and 8 are the unilateral fist *imagery* runs: the subject is shown a target on
the left or right of the screen and imagines opening and closing that fist for ~4.1 s.
Per PhysioNet's own description, T1 marks left-fist imagery and T2 right-fist imagery
in the unilateral fist runs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RUNS = (7, 8)          # unilateral fist imagery
EVENT_ID = {"left": 2, "right": 3}   # T1 -> 2, T2 -> 3 in the EDF+ annotations
SFREQ = 160.0
TMIN, TMAX = 0.5, 3.5  # seconds after cue onset; cue lasts ~4.1 s


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name)


@dataclass
class SubjectData:
    subject: int
    X: np.ndarray        # (n_trials, n_channels, n_times) volts, broadband
    X_filt: np.ndarray   # same shape, 8-30 Hz (filtered continuously, then epoched)
    y: np.ndarray        # (n_trials,) 0=left, 1=right
    runs: np.ndarray     # (n_trials,) run number
    ch_names: list[str]
    sfreq: float


def raw_path(root: str | Path, subject: int, run: int) -> Path:
    return Path(root) / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"


def load_subject(root: str | Path, subject: int, runs=RUNS) -> SubjectData:
    """Read one subject's imagery runs into cue-locked epochs."""
    import mne

    Xs, Xfs, ys, rs = [], [], [], []
    ch_names: list[str] = []
    for run in runs:
        path = raw_path(root, subject, run)
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run scripts/fetch_data.py")
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose="error")
        raw.pick("eeg")
        ch_names = [_clean(c) for c in raw.ch_names]
        events, _ = mne.events_from_annotations(raw, verbose="error")
        # Filter the continuous signal, then epoch: no per-trial edge artefacts.
        raw_filt = raw.copy().filter(8.0, 30.0, verbose="error")
        kw = dict(event_id=EVENT_ID, tmin=TMIN, tmax=TMAX, baseline=None,
                  preload=True, verbose="error")
        epochs = mne.Epochs(raw, events, **kw)
        epochs_filt = mne.Epochs(raw_filt, events, **kw)
        y = np.where(epochs.events[:, 2] == EVENT_ID["right"], 1, 0)
        Xs.append(epochs.get_data())
        Xfs.append(epochs_filt.get_data())
        ys.append(y)
        rs.append(np.full(len(y), run))
    return SubjectData(
        subject=subject,
        X=np.concatenate(Xs).astype(np.float32),
        X_filt=np.concatenate(Xfs).astype(np.float32),
        y=np.concatenate(ys),
        runs=np.concatenate(rs),
        ch_names=ch_names,
        sfreq=SFREQ,
    )


def available_subjects(root: str | Path, runs=RUNS) -> list[int]:
    found = []
    for d in sorted(Path(root).glob("S[0-9][0-9][0-9]")):
        m = re.fullmatch(r"S(\d{3})", d.name)
        if not m:
            continue
        if all(raw_path(root, int(m.group(1)), r).exists() for r in runs):
            found.append(int(m.group(1)))
    return found

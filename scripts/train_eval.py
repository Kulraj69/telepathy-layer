#!/usr/bin/env python3
"""Train and measure the decoders on real PhysioNet EEG. Writes results/ and models/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from telepathy.data import available_subjects, load_subject            # noqa: E402
from telepathy.features import bandpower_features                      # noqa: E402
from telepathy.metrics import bits_per_minute, itr_bits_per_symbol     # noqa: E402
from telepathy.models import BandpowerLDA, CspLDA, TangentLDA          # noqa: E402

RECORDED_SECONDS_PER_TRIAL = 8.3   # 4.1 s cue + 4.2 s rest, as recorded
DEPLOYED_SECONDS_PER_TRIAL = 4.0   # 3 s decision window + 1 s turnaround
MOTOR = ["fc3", "fc1", "fcz", "fc2", "fc4", "c5", "c3", "c1", "cz", "c2", "c4", "c6",
         "cp3", "cp1", "cpz", "cp2", "cp4"]


def motor_idx(ch_names):
    low = [c.lower() for c in ch_names]
    return [i for i, c in enumerate(low) if c in MOTOR]


def summarize(accs):
    a = np.asarray(accs, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}


def load_cached(data_root: str, subjects: list[int], cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["subjects"]) == subjects:
            return {int(s): {"F": z[f"F{s}"], "Xb": z[f"Xb{s}"], "Xf": z[f"Xf{s}"],
                             "y": z[f"y{s}"], "runs": z[f"runs{s}"]}
                    for s in subjects}, list(z["ch_names"]), list(z["motor_names"])
    data, ch_names, motor_names = {}, [], []
    for s in subjects:
        sd = load_subject(data_root, s)
        idx = motor_idx(sd.ch_names)
        if not ch_names:
            ch_names = sd.ch_names
            motor_names = [sd.ch_names[i] for i in idx]
        data[s] = {"F": bandpower_features(sd.X, sd.sfreq).astype(np.float32),
                   "Xb": sd.X[:, idx, :].astype(np.float32),
                   "Xf": sd.X_filt[:, idx, :].astype(np.float32),
                   "y": sd.y, "runs": sd.runs}
        print(f"loaded S{s:03d}: {len(sd.y)} trials  motor channels {len(idx)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, subjects=np.array(subjects),
                        ch_names=np.array(ch_names), motor_names=np.array(motor_names),
                        **{f"{k}{s}": v for s, d in data.items() for k, v in d.items()})
    return data, ch_names, motor_names


def cv_within_subject(d, k=5, seed=0):
    F, Xb, Xf, y = d["F"], d["Xb"], d["Xf"], d["y"]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    preds = {name: np.zeros(len(y), dtype=int) for name in ("bandpower_lda", "csp_lda", "tangent_lda")}
    for tr, te in skf.split(F, y):
        preds["bandpower_lda"][te] = BandpowerLDA().fit_features(F[tr], y[tr]).predict_features(F[te])
        preds["csp_lda"][te] = CspLDA().fit(None, y[tr], 160.0, X_filt=Xf[tr]).predict(None, X_filt=Xf[te])
        preds["tangent_lda"][te] = TangentLDA().fit(Xb[tr], y[tr]).predict(Xb[te])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache.npz"))
    ap.add_argument("--subjects", default="")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", choices=("all", "cv", "loso"), default="all")
    args = ap.parse_args()

    subjects = ([int(s) for s in args.subjects.split(",")] if args.subjects
                else available_subjects(args.data_root))
    if not subjects:
        sys.exit("no data; run scripts/fetch_data.py first")
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, ch_names, motor_names = load_cached(args.data_root, subjects, Path(args.cache))

    per_subject, pooled = {}, {k: ([], []) for k in ("bandpower_lda", "csp_lda", "tangent_lda")}
    for s in subjects:
        d = data[s]
        preds = cv_within_subject(d, seed=args.seed)
        row = {"n_trials": int(len(d["y"]))}
        for name, pred in preds.items():
            acc = accuracy_score(d["y"], pred)
            row[f"{name}_accuracy"] = float(acc)
            pooled[name][0].extend(d["y"].tolist()); pooled[name][1].extend(pred.tolist())
        per_subject[f"S{s:03d}"] = row
        print(f"  S{s:03d} cv: tangent {row['tangent_lda_accuracy']:.3f} "
              f"csp {row['csp_lda_accuracy']:.3f} bandpower {row['bandpower_lda_accuracy']:.3f}", flush=True)

    within = {}
    for name, (yt, yp) in pooled.items():
        within[name] = summarize([v[f"{name}_accuracy"] for v in per_subject.values()])
        within[name]["pooled_accuracy"] = float(accuracy_score(yt, yp))
        within[name]["pooled_confusion"] = confusion_matrix(yt, yp).tolist()

    cross_run = []
    for s in subjects:
        d = data[s]
        for train_run, test_run in ((7, 8), (8, 7)):
            tr, te = d["runs"] == train_run, d["runs"] == test_run
            if tr.sum() < 10 or te.sum() < 10:
                continue
            tl = TangentLDA().fit(d["Xb"][tr], d["y"][tr])
            bp = BandpowerLDA().fit_features(d["F"][tr], d["y"][tr])
            cross_run.append({"subject": f"S{s:03d}", "train_run": int(train_run), "test_run": int(test_run),
                              "tangent_lda_accuracy": float(accuracy_score(d["y"][te], tl.predict(d["Xb"][te]))),
                              "bandpower_lda_accuracy": float(accuracy_score(d["y"][te], bp.predict_features(d["F"][te])))})
    cross_run_summary = {k: summarize([r[f"{k}_accuracy"] for r in cross_run])
                         for k in ("tangent_lda", "bandpower_lda")}

    results_path = out_dir / "results.json"
    partial = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime_seconds": round(time.time() - t0, 1),
        "dataset": {"name": "PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0",
                    "doi": "10.13026/C28G6P", "runs": [7, 8],
                    "task": "imagined left vs right fist", "sfreq_hz": 160.0,
                    "window_s": [0.5, 3.5], "subjects": subjects,
                    "trials_total": int(sum(len(d["y"]) for d in data.values())),
                    "channels_total": len(ch_names), "channels_decoder": motor_names,
                    "chance_accuracy": 0.5},
        "within_subject_5fold": within,
        "cross_run_transfer": {"summary": cross_run_summary, "per_fold": cross_run},
        "per_subject_within": per_subject,
    }
    if args.stage in ("all", "cv"):
        results_path.write_text(json.dumps(partial, indent=2))
        print(f"wrote cv stage to {results_path}", flush=True)
    if args.stage == "cv":
        print(json.dumps({"within_subject_5fold": within, "cross_run_transfer": cross_run_summary}, indent=2))
        return

    loso = {}
    for held in subjects:
        train_s = [s for s in subjects if s != held]
        Xf_tr = np.concatenate([data[s]["Xb"] for s in train_s])
        y_tr = np.concatenate([data[s]["y"] for s in train_s])
        tl = TangentLDA().fit(Xf_tr, y_tr)
        d = data[held]
        loso[f"S{held:03d}"] = {"tangent_lda_accuracy": float(accuracy_score(d["y"], tl.predict(d["Xb"])))}
        print(f"  LOSO S{held:03d}: tangent {loso[f'S{held:03d}']['tangent_lda_accuracy']:.3f}", flush=True)
        del tl, Xf_tr
    loso_summary = {"tangent_lda": summarize([v["tangent_lda_accuracy"] for v in loso.values()])}

    best = max(within["tangent_lda"]["mean"], within["csp_lda"]["mean"], within["bandpower_lda"]["mean"])
    itr = {"accuracy_used": best,
           "decoder": "tangent-lda" if best == within["tangent_lda"]["mean"] else "baseline",
           "bits_per_symbol": itr_bits_per_symbol(best),
           "recorded_protocol": {"seconds_per_selection": RECORDED_SECONDS_PER_TRIAL,
                                 "bits_per_minute": bits_per_minute(best, RECORDED_SECONDS_PER_TRIAL)},
           "deployed_3s_window": {"seconds_per_selection": DEPLOYED_SECONDS_PER_TRIAL,
                                  "bits_per_minute": bits_per_minute(best, DEPLOYED_SECONDS_PER_TRIAL)},
           "cross_subject_accuracy": loso_summary["tangent_lda"]["mean"],
           "cross_subject_bits_per_minute": bits_per_minute(loso_summary["tangent_lda"]["mean"],
                                                            DEPLOYED_SECONDS_PER_TRIAL)}

    results = json.loads(results_path.read_text()) if results_path.exists() else partial
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["leave_one_subject_out"] = {"summary": loso_summary, "per_subject": loso}
    results["information_transfer"] = itr
    results_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("within_subject_5fold", "cross_run_transfer",
                                              "leave_one_subject_out", "information_transfer")}, indent=2))
    print(f"wrote {out_dir/'results.json'} in {results['runtime_seconds']}s")


if __name__ == "__main__":
    main()

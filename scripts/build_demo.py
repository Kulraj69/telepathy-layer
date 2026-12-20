#!/usr/bin/env python3
"""Build the demo payload: one real subject's held-out trials plus the decoder weights.

The page decodes these trials in the browser, so it ships the exact numbers the
Python decoder used: per-trial Riemannian features (computed here, from the raw
recording), the LDA weights, and the true label for each trial.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from telepathy.metrics import bits_per_minute, itr_bits_per_symbol   # noqa: E402
from telepathy.models import TangentLDA                              # noqa: E402


def main():
    z = np.load(ROOT / "data" / "cache.npz", allow_pickle=True)
    subjects = [int(s) for s in z["subjects"]]
    ch_names = [str(c) for c in z["motor_names"]]

    # Pick the median performer on the cross-run task, so the demo is not a
    # best-subject showcase. Report which one it is.
    scores = {}
    for s in subjects:
        Xb, y, runs = z[f"Xb{s}"], z[f"y{s}"], z[f"runs{s}"]
        tr, te = runs == 7, runs == 8
        m = TangentLDA().fit(Xb[tr], y[tr])
        scores[s] = float(accuracy_score(y[te], m.predict(Xb[te])))
    order = sorted(scores, key=lambda k: scores[k])
    pick = order[len(order) // 2]

    Xb, y, runs = z[f"Xb{pick}"], z[f"y{pick}"], z[f"runs{pick}"]
    c3 = ch_names.index("C3"); c4 = ch_names.index("C4")
    trials, models, truth_all, pred_all = [], {}, [], []
    for name, train_run, test_run in (("A", 7, 8), ("B", 8, 7)):
        model = TangentLDA().fit(Xb[runs == train_run], y[runs == train_run])
        te = runs == test_run
        proba = model.predict_proba(Xb[te])
        pred = (proba[:, 1] > proba[:, 0]).astype(int)
        truth = y[te]
        truth_all.extend(truth.tolist()); pred_all.extend(pred.tolist())
        export = model.to_dict()
        models[name] = {
            "trained_on_run": train_run, "tested_on_run": test_run,
            "scaler_mean": export["scaler_mean"], "scaler_scale": export["scaler_scale"],
            "coef": export["coef"][0], "intercept": export["intercept"][0]}
        feats = model._features(Xb[te])
        waves = Xb[te][:, [c3, c4], :]
        for i in range(len(truth)):
            w = waves[i]
            idx = np.linspace(0, w.shape[1] - 1, 120).astype(int)
            trials.append({
                "i": len(trials), "model": name, "true": int(truth[i]),
                "proba_left": float(proba[i, 0]),
                "features": [round(float(v), 6) for v in feats[i]],
                "wave_c3": [round(float(v), 8) for v in w[0][idx]],
                "wave_c4": [round(float(v), 8) for v in w[1][idx]]})
    truth_all = np.array(truth_all); pred_all = np.array(pred_all)
    acc = float(accuracy_score(truth_all, pred_all))
    cm = confusion_matrix(truth_all, pred_all).tolist()
    truth = truth_all

    payload = {
        "subject": f"S{pick:03d}",
        "selection": "median cross-run performer across the 15 subjects, not the best",
        "subject_scores": {f"S{s:03d}": round(scores[s], 4) for s in subjects},
        "task": "imagined left vs right fist (PhysioNet EEGMMIDB runs 7 and 8)",
        "protocol": "leave-one-run-out: every trial decoded by a model that never saw its run",
        "window_s": [0.5, 3.5],
        "sfreq": 160,
        "channels": ch_names,
        "bands": export["bands"],
        "models": models,
        "stats": {
            "n": int(len(truth)),
            "accuracy": acc,
            "confusion": cm,
            "chance": 0.5,
            "bits_per_symbol": itr_bits_per_symbol(acc),
            "bits_per_minute_3s_window": bits_per_minute(acc, 4.0),
            "frames_sent": int(len(truth)),
            "bytes_per_frame": 22,
        },
        "trials": trials,
    }
    headline = {}
    rp = ROOT / "results" / "results.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        w = r["within_subject_5fold"]; c = r.get("cross_run_transfer", {}).get("summary", {})
        headline = {
            "subjects": len(r["dataset"]["subjects"]),
            "trials": r["dataset"]["trials_total"],
            "within_subject": {k: {kk: w[k][kk] for kk in ("mean", "sd", "pooled_accuracy")} for k in w},
            "cross_run": {k: {kk: v[kk] for kk in ("mean", "sd")} for k, v in c.items()},
            "leave_one_subject_out": r.get("leave_one_subject_out", {}).get("summary", {}),
            "information_transfer": {
                "bits_per_symbol": itr_bits_per_symbol(w["tangent_lda"]["mean"]),
                "deployed_3s_window": {"bits_per_minute": bits_per_minute(w["tangent_lda"]["mean"], 4.0)},
                "recorded_protocol": {"bits_per_minute": bits_per_minute(w["tangent_lda"]["mean"], 8.3)},
            },
        }
    payload["headline"] = headline
    out = ROOT / "demo" / "data" / "demo.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(json.dumps({"subject": f"S{pick:03d}", "accuracy": acc, "confusion": cm,
                      "n": int(len(truth)), "bytes": out.stat().st_size,
                      "median_of": {k: round(v, 3) for k, v in scores.items()}}, indent=2))


if __name__ == "__main__":
    main()

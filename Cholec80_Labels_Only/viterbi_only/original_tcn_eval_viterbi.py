"""Offline temporal decoding of saved Cholec80 TCN scores. No model calls."""
import csv
import json
from pathlib import Path

import numpy as np
from surgrefine.cholec80 import TRAIN_VIDEOS, VAL_VIDEOS, TEST_VIDEOS, NUM_PHASES
from surgrefine.metrics import phase_metrics, correction_stats

BUNDLE = Path.home() / "week1-2_predictions_metrics"
OUT = Path("result")
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PSEUDOCOUNT = 0.5
KEYS = ("acc", "jacc", "f1@10", "f1@25", "f1@50", "n_seg")

def labels(v):
    rows = np.loadtxt(BUNDLE / "labels" / f"{v}.csv", delimiter=",",
                      dtype=int, skiprows=1, ndmin=2)
    assert np.array_equal(rows[:, 0], np.arange(len(rows)))
    assert np.all((0 <= rows[:, 1]) & (rows[:, 1] < NUM_PHASES))
    return rows[:, 1]

def read(v):
    with np.load(BUNDLE / "predictions/pred_tcn" / f"{v}.npz", allow_pickle=False) as d:
        p, raw = d["phase_probs"], d["phase_pred"]
    assert p.shape == (len(raw), NUM_PHASES)
    assert np.all(np.isfinite(p)) and np.all(p >= 0) and np.allclose(p.sum(1), 1, atol=1e-4)
    assert np.array_equal(p.argmax(1), raw)
    gt = labels(v)
    assert len(gt) >= len(raw)
    return np.log(np.maximum(p, 1e-8)).astype(float), raw, gt[:len(raw)]

def fit():
    init = np.full(NUM_PHASES, PSEUDOCOUNT, dtype=float)
    jump = np.full((NUM_PHASES, NUM_PHASES), PSEUDOCOUNT, dtype=float)
    for v in TRAIN_VIDEOS:
        y = labels(v)
        init[y[0]] += 1
        np.add.at(jump, (y[:-1], y[1:]), 1)
    return init / init.sum(), jump / jump.sum(1)[:, None]

def decode(logp, initial, transition, weight):
    if weight == 0:
        return logp.argmax(axis=1)
    score = logp[0] + weight * np.log(initial)
    link = weight * np.log(transition)
    ptr = np.empty(logp.shape, np.uint8)
    classes = np.arange(logp.shape[1])
    for t in range(1, len(logp)):
        step = score[:, None] + link
        ptr[t] = step.argmax(axis=0)
        score = step[ptr[t], classes] + logp[t]
    pred = np.empty(len(logp), dtype=np.int64)
    pred[-1] = score.argmax()
    for t in range(len(pred)-1, 0, -1):
        pred[t-1] = ptr[t, pred[t]]
    return pred

def summarize(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS}

init, jump = fit()
# Choose one setting by mean strict phase Jaccard on the existing validation split.
valid = {w: [] for w in WEIGHTS}
for v in VAL_VIDEOS:
    scores, raw, gt = read(v)
    for w in WEIGHTS:
        valid[w].append(phase_metrics(gt, decode(scores, init, jump, w)))
valid = {w: summarize(rows) for w, rows in valid.items()}
weight = max(WEIGHTS, key=lambda w: (valid[w]["jacc"], -w))
print("Validation grid:", json.dumps(valid))
print("Frozen transition weight:", weight, flush=True)
OUT.mkdir(exist_ok=False)
rows = {"Raw TCN": [], "Viterbi": []}
seconds = 0
for v in TEST_VIDEOS:
    scores, raw, gt = read(v)
    refined = decode(scores, init, jump, weight)
    seconds += len(raw)
    for method, pred in (("Raw TCN", raw), ("Viterbi", refined)):
        ct = correction_stats(gt,raw,pred)
        fix = np.count_nonzero((gt!=raw)&(gt==pred))
        break_ = np.count_nonzero((gt==raw)&(gt!=pred))
        rows[method].append(dict(method=method,video=v,frames_scored=len(raw),
                                 fixes=int(fix),breaks=int(break_),changed=ct["changed_frames"],
                                 **phase_metrics(gt,pred)))
    np.savez_compressed(OUT / f"{v}.npz", phase_pred=refined)
assert seconds == 76757
summary = {m: {**summarize(rs), **{k: sum(r[k] for r in rs) for k in ("fixes","breaks","changed")}}
           for m, rs in rows.items()}
assert np.isclose(summary["Raw TCN"]["acc"], 91.1566604) and np.isclose(summary["Raw TCN"]["jacc"],76.9609472)
with (OUT / "per_video.csv").open("x") as f:
    w = csv.DictWriter(f, fieldnames=list(rows["Raw TCN"][0]))
    w.writeheader()
    for rs in rows.values():
        w.writerows(rs)
result = dict(train=TRAIN_VIDEOS, val=VAL_VIDEOS, test=TEST_VIDEOS, seconds=seconds,
              chosen_weight=weight, validation=valid, fit_pseudocount=PSEUDOCOUNT,
              start_prior=init.tolist(), transitions=jump.tolist(), test_metrics=summary)
(OUT / "metrics.json").write_text(json.dumps(result,indent=2)+"\n")
print("Test:", json.dumps(summary))

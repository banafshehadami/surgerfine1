"""Run the original frozen Viterbi decoder and verify the two held-out results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify_labels_only import BACKS, METRICS, ROOT, readj, score
from viterbi_only.decoder import decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-csv", type=Path, help="Write recalculated results to a new file")
    args = p.parse_args()
    work = ROOT / "viterbi_only"
    cfg = json.loads((work / "frozen_config.json").read_text())
    initial = np.asarray(cfg["start_prior"])
    transition = np.asarray(cfg["transitions"])
    weight = cfg["chosen_weight"]
    videos = [f"video{i}" for i in range(49, 81)]
    if cfg["test"] != videos or weight != 4.0:
        raise ValueError("Unexpected test split or transition weight")
    with (ROOT / "Cholec80_Viterbi_Only_Results.csv").open() as f:
        r = csv.DictReader(f)
        fields, rows = r.fieldnames, list(r)
    if len(rows) != 2 or {r["Backbone"] for r in rows} != set(BACKS):
        raise ValueError("Expected the two backbone control rows")
    for row in rows:
        bb = BACKS[row["Backbone"]]
        plan = readj(ROOT / "exact_prompts" / f"{bb}-labels.jsonl")
        scores, frames = [], 0
        for v in videos:
            n = plan[v]["seconds"]
            with np.load(work / bb / "scores" / f"{v}.npz", allow_pickle=False) as f:
                probs = f["phase_probs"][:n]
            if probs.shape != (n, 7) or not np.isfinite(probs).all():
                raise ValueError(f"Invalid score matrix: {bb}/{v}")
            pred = decode(np.log(np.maximum(probs, 1e-8)).astype(float),
                          initial, transition, weight)
            with np.load(work / bb / "reference_decoded" / f"{v}.npz",
                         allow_pickle=False) as f:
                np.testing.assert_array_equal(pred, f["phase_pred"][:n], err_msg=f"{bb}/{v}")
            gt = np.loadtxt(ROOT / "inputs" / "ground_truth" / f"{v}.csv",
                            delimiter=",", dtype=int, skiprows=1, ndmin=2)[:n]
            np.testing.assert_array_equal(gt[:, 0], np.arange(n))
            scores.append(score(gt[:, 1], pred))
            frames += n
        if frames != 76757:
            raise ValueError(f"Unexpected frame count: {frames}")
        for metric, value in zip(METRICS, np.mean(scores, axis=0), strict=True):
            measured = f"{value:.6f}"
            if measured != row[metric]:
                raise ValueError(f"{bb} {metric}: measured {measured}, expected {row[metric]}")
            row[metric] = measured
    if args.write_csv:
        with args.write_csv.open("x", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)
    print("PASS: 64 decoded timelines match the originals exactly; both metric rows match at six decimals.")


if __name__ == "__main__":
    main()

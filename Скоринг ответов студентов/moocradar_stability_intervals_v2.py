"""Per-split student-cluster intervals for MoocRadar cross-course history."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def run(predictions_path, output_path):
    groups = defaultdict(list)
    with Path(predictions_path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            groups[int(row["seed"])].append(row)
    report = []
    for seed, rows in sorted(groups.items()):
        y = np.asarray([int(r["target"]) for r in rows])
        users, inverse = np.unique([r["user_id"] for r in rows], return_inverse=True)
        counts = np.bincount(inverse)
        rng = np.random.default_rng(2027 + seed)
        draws = rng.integers(len(users), size=(5000, len(users)))
        for left, right in (("summary_all", "summary_same"),
                            ("ordered_all", "ordered_same")):
            delta = loss(y, [float(r[left + "_p"]) for r in rows]) - loss(
                y, [float(r[right + "_p"]) for r in rows])
            sums = np.bincount(inverse, weights=delta)
            estimates = sums[draws].sum(1) / counts[draws].sum(1)
            report.append({"seed": seed, "left": left, "right": right,
                           "targets": len(rows), "students": len(users),
                           "delta_logloss": float(delta.mean()),
                           "bootstrap_low": float(np.quantile(estimates, 0.025)),
                           "bootstrap_high": float(np.quantile(estimates, 0.975))})
    Path(output_path).write_text(json.dumps({
        "comparisons": report,
        "caution": "The five student splits overlap; their intervals are not independent replications."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])

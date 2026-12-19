"""Descriptive sensitivity of the paired Perseus/GRU comparison to history ties."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)

def run(input_path, results_dir):
    with np.load(input_path) as x:
        event_time = x["event_time"]
        lengths = x["length"]
    grouped = defaultdict(dict)
    with (Path(results_dir) / "predictions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            grouped[int(row["index"])][row["model"] + "_" + row["start"]] = row
    output = {}
    for name, select in (("no_ties", False), ("has_ties", True)):
        indices = []
        for i in sorted(grouped):
            t = event_time[i, :int(lengths[i])]
            tied = len(t) != len(set(t.tolist()))
            if tied == select:
                indices.append(i)
        users = np.asarray([grouped[i]["gru_0"]["user_id"] for i in indices])
        y = np.asarray([int(grouped[i]["gru_0"]["target"]) for i in indices])
        p = {}
        for model in ("gru", "perseus_bert"):
            p[model] = np.mean([[float(grouped[i][f"{model}_{start}"]["probability"])
                                 for i in indices] for start in (0, 1)], axis=0)
        delta = loss(y, p["perseus_bert"]) - loss(y, p["gru"])
        unique, inv = np.unique(users, return_inverse=True)
        counts = np.bincount(inv)
        sums = np.bincount(inv, weights=delta)
        sample = np.random.default_rng(20261216 + int(select)).integers(
            len(unique), size=(5000, len(unique)))
        estimates = sums[sample].sum(1) / counts[sample].sum(1)
        output[name] = {"targets": len(indices), "students": len(unique),
                        "gru_logloss": float(loss(y, p["gru"]).mean()),
                        "perseus_logloss": float(loss(y, p["perseus_bert"]).mean()),
                        "perseus_minus_gru": float(delta.mean()),
                        "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist()}
    (Path(results_dir) / "tie_sensitivity.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    run(*sys.argv[1:3])


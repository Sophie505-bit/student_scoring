"""Paired student-cluster comparison of MoocRadar summary and validated GRU runs.

Usage: python moocradar_gru_joint_audit_v2.py BASELINE.csv GRU.csv.gz OUTPUT.csv
"""

import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def key(row):
    return tuple(row[field] for field in
                 ("seed", "user_id", "time", "problem_id", "course_id", "target"))


def loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def interval(delta, users, seed):
    unique, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(unique), size=(3000, len(unique)))
    distribution = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return np.quantile(distribution, [0.025, 0.975]), len(unique)


def run(baseline_path, gru_path, output_path):
    baseline = {}
    for row in rows(baseline_path):
        k = key(row)
        if k in baseline:
            raise ValueError(f"duplicate baseline target: {k}")
        baseline[k] = row
    gru = defaultdict(dict)
    for row in rows(gru_path):
        k = key(row)
        model = row["model"]
        if model in gru[k]:
            raise ValueError(f"duplicate GRU prediction: {k}, {model}")
        gru[k][model] = float(row["probability"])
    if set(gru) != set(baseline):
        raise ValueError(f"target mismatch: baseline={len(baseline)}, GRU={len(gru)}")
    pairs = (("gru_all_ensemble", "gru_same_ensemble"),
             ("gru_all_ensemble", "summary_all_p"),
             ("gru_same_ensemble", "summary_same_p"),
             ("summary_all_p", "summary_same_p"))
    result = []
    for seed in range(42, 47):
        keys = sorted(k for k in baseline if int(k[0]) == seed)
        y = np.asarray([int(k[5]) for k in keys])
        users = np.asarray([k[1] for k in keys])
        for left, right in pairs:
            def pred(name):
                if name.startswith("gru_"):
                    return np.asarray([gru[k][name] for k in keys])
                return np.asarray([float(baseline[k][name]) for k in keys])
            delta = loss(y, pred(left)) - loss(y, pred(right))
            ci, n = interval(delta, users, 2030 + seed)
            result.append({"seed": seed, "left": left, "right": right,
                           "targets": len(keys), "students": n,
                           "delta_logloss": float(delta.mean()),
                           "bootstrap_low": float(ci[0]), "bootstrap_high": float(ci[1])})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        print(row)


if __name__ == "__main__":
    run(*sys.argv[1:4])

"""Check paired RQ1 predictions and estimate a student-cluster interval."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def loss(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, np.float64)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def audit(folder):
    folder = Path(folder)
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    grouped = defaultdict(dict)
    for row in rows:
        key = int(row["index"])
        model = row["model"] + "_" + row["start"]
        assert model not in grouped[key]
        grouped[key][model] = row
    keys = sorted(grouped)
    assert all(len(grouped[k]) == 5 for k in keys)
    assert all(len({grouped[k][m]["target"] for m in grouped[k]}) == 1 for k in keys)
    assert all(len({grouped[k][m]["user_id"] for m in grouped[k]}) == 1 for k in keys)
    y = np.asarray([int(grouped[k]["logistic_base_0"]["target"]) for k in keys])
    users = np.asarray([grouped[k]["logistic_base_0"]["user_id"] for k in keys])
    model_p = {}
    for mode in ("submit_only", "heterogeneous"):
        model_p[mode] = np.mean([[float(grouped[k][f"{mode}_{start}"]["probability"])
                                  for k in keys] for start in (0, 1)], axis=0)
    model_p["logistic_base"] = np.asarray([float(grouped[k]["logistic_base_0"]["probability"])
                                            for k in keys])
    metric = {name: float(loss(y, p).mean()) for name, p in model_p.items()}
    delta = loss(y, model_p["heterogeneous"]) - loss(y, model_p["submit_only"])
    unique, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=delta, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    rng = np.random.default_rng(20261215)
    sample = rng.integers(len(unique), size=(5000, len(unique)))
    estimates = sums[sample].sum(1) / counts[sample].sum(1)
    result = {"test_targets": len(keys), "test_students": len(unique),
              "logloss": metric, "heterogeneous_minus_submit_only": float(delta.mean()),
              "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
              "better_for_heterogeneous": bool(delta.mean() < 0)}
    (folder / "paired_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    audit(sys.argv[1])

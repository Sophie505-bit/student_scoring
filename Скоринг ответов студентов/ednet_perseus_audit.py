"""Paired student-level audit for the EdNet Perseus BERT vs GRU pilot."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

def loss(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))

def auc(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n1, n0 = int(y.sum()), len(y) - int(y.sum())
    order = np.argsort(p)
    ranks = np.empty(len(y))
    ranks[order] = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def run(folder, prior_folder):
    folder, prior_folder = Path(folder), Path(prior_folder)
    new = defaultdict(dict)
    for row in read(folder / "predictions.csv"):
        key = int(row["index"])
        assert row["model"] + "_" + row["start"] not in new[key]
        new[key][row["model"] + "_" + row["start"]] = row
    old = defaultdict(dict)
    for row in read(prior_folder / "predictions.csv"):
        old[int(row["index"])][row["model"] + "_" + row["start"]] = row
    indices = sorted(new)
    assert set(indices) == set(old) and len(indices) == 7111
    assert all(len(new[i]) == 4 for i in indices)
    users = np.asarray([new[i]["gru_0"]["user_id"] for i in indices])
    y = np.asarray([int(new[i]["gru_0"]["target"]) for i in indices])
    assert len(set(users)) == 43
    for i, index in enumerate(indices):
        assert len({r["target"] for r in new[index].values()}) == 1
        assert old[index]["logistic_base_0"]["target"] == str(y[i])
        assert old[index]["logistic_base_0"]["user_id"] == users[i]
        assert old[index]["logistic_base_0"]["time_ms"] == new[index]["gru_0"]["time_ms"]
        assert old[index]["logistic_base_0"]["question_id"] == new[index]["gru_0"]["question_id"]
    p = {}
    for model in ("gru", "perseus_bert"):
        p[model] = np.mean([[float(new[index][f"{model}_{start}"]["probability"])
                             for index in indices] for start in (0, 1)], axis=0)
    p["logistic_base"] = np.asarray([float(old[index]["logistic_base_0"]["probability"])
                                      for index in indices])
    p["prior_two_stream_gru"] = np.mean(
        [[float(old[index][f"submit_only_{start}"]["probability"]) for index in indices]
         for start in (0, 1)], axis=0)
    metrics = {model: {"logloss": float(loss(y, value).mean()),
                       "brier": float(np.mean((value - y) ** 2)),
                       "auc": auc(y, value)} for model, value in p.items()}
    unique, inv = np.unique(users, return_inverse=True)
    counts = np.bincount(inv)
    sample = np.random.default_rng(20261216).integers(len(unique), size=(5000, len(unique)))
    comparisons = {}
    for left, right in (("perseus_bert", "gru"),
                        ("perseus_bert", "logistic_base"),
                        ("gru", "logistic_base")):
        d = loss(y, p[left]) - loss(y, p[right])
        sums = np.bincount(inv, weights=d)
        estimates = sums[sample].sum(1) / counts[sample].sum(1)
        comparisons[left + "_minus_" + right] = {
            "delta_logloss": float(d.mean()),
            "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist()}
    result = {"test_targets": len(y), "test_students": len(unique),
              "metrics": metrics, "comparisons": comparisons,
              "aligned_to_prior_ednet_targets": True}
    (folder / "paired_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    run(*sys.argv[1:3])


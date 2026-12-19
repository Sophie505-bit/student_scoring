"""Summarize aligned EdNet RQ1 predictions for three student splits."""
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

def run(root):
    root = Path(root)
    aggregate = defaultdict(dict)
    for row in read(root / "Повторы" / "aggregate_predictions.csv"):
        key = (int(row["seed"]), int(row["index"]))
        assert key not in aggregate
        aggregate[key] = row
    outputs, subgroups = [], []
    for seed in (42, 43, 44):
        folder = root if seed == 42 else root / "Повторы" / f"seed_{seed}"
        rows = read(folder / "predictions.csv")
        no_item_rows = read(root / "Без точного item_id" / f"seed_{seed}" / "predictions.csv")
        grouped = defaultdict(dict)
        for row in rows:
            key = int(row["index"])
            model = row["model"] + "_" + row["start"]
            assert model not in grouped[key]
            grouped[key][model] = row
        indices = sorted(grouped)
        no_item = defaultdict(dict)
        for row in no_item_rows:
            if row["model"] == "heterogeneous_no_item":
                no_item[int(row["index"])][int(row["start"])] = row
        assert all(len(grouped[k]) == 5 for k in indices)
        assert all((seed, k) in aggregate for k in indices)
        assert set(indices) == set(no_item) and all(len(v) == 2 for v in no_item.values())
        y = np.asarray([int(grouped[k]["logistic_base_0"]["target"]) for k in indices])
        users = np.asarray([grouped[k]["logistic_base_0"]["user_id"] for k in indices])
        assert all(aggregate[seed, k]["target"] == str(y[i]) for i, k in enumerate(indices))
        p = {}
        for mode in ("submit_only", "heterogeneous"):
            p[mode] = np.mean([[float(grouped[k][f"{mode}_{start}"]["probability"])
                                for k in indices] for start in (0, 1)], axis=0)
        p["logistic_base"] = np.asarray([float(grouped[k]["logistic_base_0"]["probability"])
                                         for k in indices])
        p["logistic_event_counts"] = np.asarray([float(aggregate[seed, k]["probability"])
                                                 for k in indices])
        p["heterogeneous_no_item"] = np.asarray([
            np.mean([float(no_item[k][start]["probability"]) for start in (0, 1)]) for k in indices])
        metrics = {name: float(loss(y, value).mean()) for name, value in p.items()}
        unique, inv = np.unique(users, return_inverse=True)
        counts = np.bincount(inv, minlength=len(unique))
        rng = np.random.default_rng(202700 + seed)
        sample = rng.integers(len(unique), size=(5000, len(unique)))
        for left, right in (("heterogeneous", "submit_only"),
                            ("heterogeneous_no_item", "submit_only"),
                            ("heterogeneous", "heterogeneous_no_item"),
                            ("logistic_event_counts", "logistic_base"),
                            ("heterogeneous", "logistic_event_counts")):
            delta = loss(y, p[left]) - loss(y, p[right])
            sums = np.bincount(inv, weights=delta, minlength=len(unique))
            sims = sums[sample].sum(1) / counts[sample].sum(1)
            lo, hi = np.quantile(sims, [0.025, 0.975])
            outputs.append({"seed": seed, "test_students": len(unique), "test_targets": len(y),
                            "left": left, "right": right, "delta_logloss": float(delta.mean()),
                            "bootstrap_low": float(lo), "bootstrap_high": float(hi),
                            **{name + "_logloss": value for name, value in metrics.items()}})
        print(seed, metrics, flush=True)
    with (root / "Повторы" / "three_split_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    mean = {}
    for model in ("submit_only", "heterogeneous", "heterogeneous_no_item", "logistic_base", "logistic_event_counts"):
        mean[model] = float(np.mean([r[model + "_logloss"] for r in outputs if r["left"] == "heterogeneous" and r["right"] == "submit_only"]))
    (root / "Повторы" / "three_split_mean.json").write_text(json.dumps(mean, indent=2), encoding="utf-8")
    print("macro-split means", mean)

if __name__ == "__main__":
    run(sys.argv[1])


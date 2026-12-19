"""Summarize the five public baselines with student-cluster intervals."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(folder):
    folder = Path(folder)
    metrics = read(folder / "metrics.csv")
    students = read(folder / "student_loss_sums.csv")
    totals = defaultdict(lambda: defaultdict(float))
    for row in metrics:
        key = (row["dataset"], row["model"])
        n = int(row["targets"])
        totals[key]["targets"] += n
        for field in ("logloss", "brier", "auc"):
            totals[key][field] += n * float(row[field])
    summary = [{"dataset": dataset, "model": model,
                "targets": int(value["targets"]),
                **{field: value[field] / value["targets"] for field in ("logloss", "brier", "auc")}}
               for (dataset, model), value in sorted(totals.items())]
    grouped = defaultdict(dict)
    for row in students:
        key = (row["dataset"], row["student"])
        grouped[key][row["model"]] = (float(row["loss_sum"]), int(row["targets"]))
    comparisons = []
    for dataset in sorted({key[0] for key in grouped}):
        keys = [key for key in grouped if key[0] == dataset]
        models = sorted(grouped[keys[0]])
        assert all(sorted(grouped[key]) == models for key in keys)
        counts = np.asarray([grouped[key]["logistic"][1] for key in keys])
        rng = np.random.default_rng(2027)
        draws = rng.integers(len(keys), size=(3000, len(keys)))
        for model in models:
            if model == "logistic":
                continue
            sums = np.asarray([grouped[key][model][0] - grouped[key]["logistic"][0]
                               for key in keys])
            estimates = sums[draws].sum(1) / counts[draws].sum(1)
            comparisons.append({"dataset": dataset, "left": model, "right": "logistic",
                                "students": len(keys), "targets": int(counts.sum()),
                                "delta_logloss": float(sums.sum() / counts.sum()),
                                "bootstrap_low": float(np.quantile(estimates, 0.025)),
                                "bootstrap_high": float(np.quantile(estimates, 0.975))})
    write(folder / "summary.csv", summary)
    write(folder / "comparisons.csv", comparisons)
    (folder / "summary.json").write_text(json.dumps({
        "metrics": summary, "paired_student_intervals": comparisons,
        "auc_note": "AUC is averaged across outer folds weighted by their target counts; within-fold ties use midranks."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in summary:
        print(row["dataset"], row["model"], round(row["logloss"], 5), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

"""Repeated user splits and order-aware lag baseline on the same MoocRadar targets."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from moocradar_rq2_experiment import (auc, build_targets, fit_logistic, losses,
                                       make_matrix, task_prior, user_split)

SEEDS = (42, 43, 44, 45, 46)


def ordered_matrix(rows, train, prior, variant):
    base = make_matrix(rows, train, prior, variant)
    name = f"sequence_last20_{variant}"
    tail = np.zeros((len(rows), 20 * 4), dtype=float)
    for i, row in enumerate(rows):
        for lag, (correct, log_gap, same_course) in enumerate(row[name]):
            tail[i, 4 * lag:4 * lag + 4] = correct, log_gap, same_course, 1.0
    # Training-only scaling; zero-padded events are identified by their mask.
    center = tail[train].mean(axis=0)
    scale = tail[train].std(axis=0)
    tail = (tail - center) / np.maximum(scale, 1e-8)
    return np.column_stack((base, tail))


def run(problem_path, sequence_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, _, selection = build_targets(problem_path, sequence_path)
    y = np.array([r["target"] for r in rows], dtype=float)
    measures = []
    predictions = []
    for seed in SEEDS:
        train = user_split(rows, seed)
        idx = np.flatnonzero(~train)
        prior, _ = task_prior(rows, train)
        models = {"task_prior": prior}
        for variant in ("same", "all"):
            x = make_matrix(rows, train, prior, variant)
            models[f"summary_{variant}"] = fit_logistic(x, y, train)
            x_ordered = ordered_matrix(rows, train, prior, variant)
            models[f"ordered_{variant}"] = fit_logistic(x_ordered, y, train)
        for name, p in models.items():
            measures.append({"seed": seed, "model": name, "test_users": len({rows[i]["user_id"] for i in idx}),
                             "test_targets": len(idx), "logloss": float(losses(y[idx], p[idx]).mean()),
                             "brier": float(((y[idx] - p[idx]) ** 2).mean()), "auc": auc(y[idx], p[idx])})
        for i in idx:
            predictions.append({"seed": seed, "user_id": rows[i]["user_id"], "time": rows[i]["time"],
                                "problem_id": rows[i]["problem_id"], "course_id": rows[i]["course_id"],
                                "target": rows[i]["target"],
                                **{f"{name}_p": float(p[i]) for name, p in models.items()}})
        print(f"seed {seed}: {len(idx)} targets; " +
              ", ".join(f"{name}={losses(y[idx], p[idx]).mean():.5f}" for name, p in models.items()),
              flush=True)
    with (output_dir / "stability_metrics.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(measures[0]))
        writer.writeheader()
        writer.writerows(measures)
    with (output_dir / "stability_predictions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    paired = []
    for seed in SEEDS:
        d = {r["model"]: r for r in measures if r["seed"] == seed}
        paired.append({"seed": seed,
                       "summary_all_minus_same": d["summary_all"]["logloss"] - d["summary_same"]["logloss"],
                       "ordered_all_minus_same": d["ordered_all"]["logloss"] - d["ordered_same"]["logloss"],
                       "ordered_all_minus_summary_all": d["ordered_all"]["logloss"] - d["summary_all"]["logloss"]})
    report = {"selection": selection, "seeds": SEEDS,
              "models": {"summary": "smoothed task prior + course + historical aggregates",
                         "ordered": "same inputs plus labels, elapsed time, course match and padding mask for last 20 events, newest first; logistic readout, not GRU"},
              "paired_logloss_differences": paired,
              "mean_paired_differences": {key: float(np.mean([r[key] for r in paired])) for key in paired[0] if key != "seed"},
              "test_targets_total_over_splits": len(predictions),
              "caution": "Overlapping user partitions across seeds; means are descriptive, not independent-sample confidence intervals. Ordered model is an order-aware baseline, not a recurrent neural network."}
    (output_dir / "stability_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(*sys.argv[1:])

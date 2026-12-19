"""Per-course and macro metrics for the saved matched MOOCCubeX predictions."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ednet_protocol import auc_midrank


MODELS = ("answers", "video", "perseus")


def metrics(rows, model):
    y = np.asarray([int(r["target"]) for r in rows])
    p = np.clip(np.asarray([float(r[model]) for r in rows]), 1e-7, 1 - 1e-7)
    return {"logloss": float(np.mean(-y * np.log(p) - (1 - y) * np.log1p(-p))),
            "brier": float(np.mean((y - p) ** 2)), "auc": auc_midrank(y, p)}


def run(input_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(input_path, "rt", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    groups = defaultdict(list)
    for row in rows:
        groups[row["course_id"]].append(row)
    by_course = []
    for course, group in sorted(groups.items()):
        for model in MODELS:
            by_course.append({"course_id": course, "targets": len(group),
                              "students": len({r["user_id"] for r in group}),
                              "model": model, **metrics(group, model)})
    with (output / "course_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(by_course[0]))
        writer.writeheader(); writer.writerows(by_course)
    contrasts = []
    for course, group in sorted(groups.items()):
        y = np.asarray([int(r["target"]) for r in group])
        users, inverse = np.unique([r["user_id"] for r in group], return_inverse=True)
        counts = np.bincount(inverse)
        draws = np.random.default_rng(2027).integers(len(users), size=(2000, len(users)))
        for left, right in (("video", "answers"), ("perseus", "answers")):
            a = np.clip(np.asarray([float(r[left]) for r in group]), 1e-7, 1 - 1e-7)
            b = np.clip(np.asarray([float(r[right]) for r in group]), 1e-7, 1 - 1e-7)
            delta = -y * np.log(a) - (1 - y) * np.log1p(-a) + y * np.log(b) + (1 - y) * np.log1p(-b)
            sums = np.bincount(inverse, weights=delta)
            estimates = sums[draws].sum(1) / counts[draws].sum(1)
            contrasts.append({"course_id": course, "left": left, "right": right,
                              "targets": len(group), "students": len(users),
                              "delta_logloss": float(delta.mean()),
                              "bootstrap_low": float(np.quantile(estimates, 0.025)),
                              "bootstrap_high": float(np.quantile(estimates, 0.975))})
    with (output / "course_contrasts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(contrasts[0]))
        writer.writeheader(); writer.writerows(contrasts)
    summary = {"targets": len(rows), "courses": len(groups),
               "meaning": "Macro metrics are unweighted averages across courses with a defined AUC; pooled AUC mixes courses.",
               "models": {}}
    for model in MODELS:
        course_rows = [r for r in by_course if r["model"] == model]
        summary["models"][model] = {
            "pooled": metrics(rows, model),
            "macro_logloss": float(np.mean([r["logloss"] for r in course_rows])),
            "macro_brier": float(np.mean([r["brier"] for r in course_rows])),
            "macro_auc": float(np.mean([r["auc"] for r in course_rows if r["auc"] is not None])),
            "courses_with_defined_auc": sum(r["auc"] is not None for r in course_rows)}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])

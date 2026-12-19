"""Student-cluster intervals for the existing matched MOOCCubeX video predictions."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def describe(rows, seed):
    y = np.asarray([int(r["target"]) for r in rows])
    base = np.asarray([float(r["answers"]) for r in rows])
    video = np.asarray([float(r["video"]) for r in rows])
    users = np.asarray([r["user_id"] for r in rows])
    unique, inverse = np.unique(users, return_inverse=True)
    delta = loss(y, video) - loss(y, base)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(unique), size=(5000, len(unique)))
    estimates = sums[draws].sum(1) / counts[draws].sum(1)
    return {"targets": len(rows), "students": len(unique),
            "answers_logloss": float(loss(y, base).mean()),
            "video_logloss": float(loss(y, video).mean()),
            "video_minus_answers": float(delta.mean()),
            "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist()}


def run(input_path, output_path):
    with gzip.open(input_path, "rt", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    subsets = {"all": rows,
               "both20": [r for r in rows if r["both20"] == "True"],
               "prior_video": [r for r in rows if int(r["prior_video_segments"]) > 0],
               "no_prior_video": [r for r in rows if int(r["prior_video_segments"]) == 0]}
    report = {name: describe(group, 20261220 + k) for k, (name, group) in enumerate(subsets.items())
              if group}
    report["scope"] = ("Paired baseline predictions on the same target attempts; "
                       "subgroup membership is descriptive, not a causal intervention.")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])

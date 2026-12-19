"""Transfer to a held-out MoocRadar course with matched history features."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from moocradar_rq2_experiment import (auc, build_targets, fit_logistic, losses,
                                       make_matrix, task_prior)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(problem_path, sequence_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, _, selection = build_targets(problem_path, sequence_path)
    counts = Counter(r["course_id"] for r in rows)
    course_users = {c: len({r["user_id"] for r in rows if r["course_id"] == c})
                    for c in counts}
    courses = [c for c, n in counts.items() if n >= 500 and course_users[c] >= 20]
    y = np.asarray([r["target"] for r in rows], dtype=float)
    summary, predictions = [], []
    for course in sorted(courses):
        train = np.asarray([r["course_id"] != course for r in rows])
        test = ~train
        prior, _ = task_prior(rows, train)
        p = {"task_prior": prior}
        for variant in ("same", "all"):
            x = make_matrix(rows, train, prior, variant)
            p[variant] = fit_logistic(x, y, train)
        idx = np.flatnonzero(test)
        users, inverse = np.unique([rows[i]["user_id"] for i in idx], return_inverse=True)
        d = losses(y[idx], p["all"][idx]) - losses(y[idx], p["same"][idx])
        counts_user = np.bincount(inverse)
        sums_user = np.bincount(inverse, weights=d)
        rng = np.random.default_rng(2027)
        draws = rng.integers(len(users), size=(3000, len(users)))
        estimates = sums_user[draws].sum(1) / counts_user[draws].sum(1)
        for model, probability in p.items():
            summary.append({"held_out_course": course, "model": model,
                            "train_targets": int(train.sum()), "test_targets": len(idx),
                            "test_students": len(users),
                            "logloss": float(losses(y[idx], probability[idx]).mean()),
                            "brier": float(np.mean((y[idx] - probability[idx]) ** 2)),
                            "auc": auc(y[idx], probability[idx])})
        for i in idx:
            predictions.append({"course_id": course, "user_id": rows[i]["user_id"],
                                "time": rows[i]["time"], "problem_id": rows[i]["problem_id"],
                                "target": rows[i]["target"],
                                **{name + "_p": float(value[i]) for name, value in p.items()}})
        print(course, len(idx), len(users), "all-minus-same", float(d.mean()), flush=True)
        (output / (course + "_contrast.json")).write_text(json.dumps({
            "held_out_course": course, "all_minus_same_logloss": float(d.mean()),
            "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "test_students": len(users), "test_targets": len(idx)}, indent=2), encoding="utf-8")
    for name, data in (("metrics.csv", summary), ("predictions.csv", predictions)):
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    (output / "protocol.json").write_text(json.dumps({
        "problem_sha256": sha256(problem_path), "sequence_sha256": sha256(sequence_path),
        "selection": selection, "held_out_courses": sorted(courses),
        "minimum_course_targets": 500, "minimum_course_students": 20,
        "split": "all selected targets in held-out course are test; other courses are train",
        "student_overlap": "allowed across courses; earlier observed answers may appear in test history",
        "task_prior": "five-fold student-grouped crossfit in train; train-only full fit in test",
        "uncertainty": "student-cluster bootstrap within each held-out course"
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run(*sys.argv[1:4])

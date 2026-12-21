"""Paired RQ2 audit: same-course+video versus provably earlier other courses."""

import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "Межкурсовая история"
BASE = HERE / "Табличный контроль с видео" / "predictions.csv.gz"
MULTI = OUT / "Модель с другими курсами" / "predictions.csv.gz"


def read(path):
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ix = int(row["row_index"])
            assert ix not in result
            result[ix] = ((int(row["user_id"]), int(row["offering_id"]),
                           int(row["question_id"]), float(row["target_day"]),
                           int(row["target"])), float(row["probability"]))
    return result


def loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def paired(users, baseline, candidate):
    difference = candidate - baseline
    distinct, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(2026).integers(len(distinct), size=(2000, len(distinct)))
    samples = sums[draws].sum(1) / counts[draws].sum(1)
    return {"delta_logloss": float(difference.mean()),
            "ci_low": float(np.quantile(samples, .025)),
            "ci_high": float(np.quantile(samples, .975)),
            "test_targets": len(users), "test_students": len(distinct)}


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    a, b = read(BASE), read(MULTI)
    assert a.keys() == b.keys()
    ix = sorted(a)
    assert all(a[i][0] == b[i][0] for i in ix)
    users = np.array([a[i][0][0] for i in ix])
    y = np.array([a[i][0][4] for i in ix], np.float64)
    baseline = loss(y, np.array([a[i][1] for i in ix]))
    multi = loss(y, np.array([b[i][1] for i in ix]))
    with np.load(HERE / "grouped_sequence_inputs.npz") as file:
        courses = file["course"][ix]
    result = {"candidate": "video_plus_safe_other_courses",
              "reference": "video_same_course_only",
              "baseline_logloss": float(baseline.mean()),
              "candidate_logloss": float(multi.mean()),
              **paired(users, baseline, multi)}
    write(OUT / "paired_vs_same_course.csv", [result])
    per_course = []
    for course in np.unique(courses):
        chosen = courses == course
        per_course.append({"course_id": int(course),
                           "baseline_logloss": float(baseline[chosen].mean()),
                           "candidate_logloss": float(multi[chosen].mean()),
                           **paired(users[chosen], baseline[chosen], multi[chosen])})
    write(OUT / "per_course.csv", per_course)
    summary = {"protocol": "different course; latest possible source timestamp strictly before earliest possible target timestamp",
               "all_target_keys_match": True, "result": result,
               "test_courses": len(per_course),
               "courses_better": sum(row["delta_logloss"] < 0 for row in per_course),
               "courses_worse": sum(row["delta_logloss"] > 0 for row in per_course),
               "courses_with_at_least_10_test_students": sum(row["test_students"] >= 10 for row in per_course),
               "adequate_size_course_results": [row for row in per_course if row["test_students"] >= 10],
               "interval_note": "student-cluster percentile bootstrap, 2000 resamples; per-course intervals with few students are descriptive"}
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

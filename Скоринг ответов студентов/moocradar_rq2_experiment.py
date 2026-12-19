"""Paired same-course vs cross-course history experiment on original MoocRadar.

Usage: python moocradar_rq2_experiment.py problem.json student-problem-fine.json output_dir
Only numpy is required besides the Python standard library. Source files are read,
never modified. Target labels are first attempts after >=20 strictly earlier answers
and at least one earlier answer from another course.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np

SEED = 42
NUMERIC_SAME = ("same_n", "same_rate", "same_last5", "same_gap_days")
NUMERIC_OTHER = ("other_n", "other_rate", "other_last5", "other_gap_days", "other_courses")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_courses(path):
    courses = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                obj = json.loads(line)
                pid = str(obj["problem_id"])
                if pid in courses and courses[pid] != obj.get("course_id"):
                    raise ValueError(f"Conflicting course for {pid}")
                courses[pid] = obj.get("course_id")
    return courses


def features_from_history(seq, target_time, target_course):
    same = [e for e in seq if e["course_id"] == target_course]
    other = [e for e in seq if e["course_id"] != target_course]

    def summary(events, prefix):
        n = len(events)
        return {
            f"{prefix}_n": math.log1p(n),
            f"{prefix}_rate": sum(e["target"] for e in events) / n if n else 0.0,
            f"{prefix}_last5": sum(e["target"] for e in events[-5:]) / min(5, n) if n else 0.0,
            f"{prefix}_gap_days": min(365.0, (target_time - events[-1]["dt"]).total_seconds() / 86400) if n else 365.0,
        }

    result = summary(same, "same") | summary(other, "other")
    result["other_courses"] = math.log1p(len({e["course_id"] for e in other}))
    return result


def build_targets(problem_path, sequence_path):
    courses = read_courses(problem_path)
    with Path(sequence_path).open(encoding="utf-8") as source:
        users = json.load(source)
    rows = []
    example = None
    audit = Counter()
    for obj in users:
        raw = obj.get("seq", [])
        if not raw:
            continue
        ordered = sorted(raw, key=lambda e: (str(e.get("submit_time", "")), str(e.get("log_id", ""))))
        history = []
        seen = set()
        pos = 0
        while pos < len(ordered):
            time = ordered[pos].get("submit_time")
            end = pos + 1
            while end < len(ordered) and ordered[end].get("submit_time") == time:
                end += 1
            block = ordered[pos:end]
            block_pids = Counter(e.get("problem_id") for e in block)
            if time:
                dt = datetime.fromisoformat(time)
                for event in block:
                    pid = event.get("problem_id")
                    course = courses.get(pid)
                    user = event.get("user_id")
                    label = event.get("is_correct")
                    first = pid not in seen and block_pids[pid] == 1 and event.get("attempts") == 1
                    if not (user and course and label in (0, 1) and first):
                        audit["excluded_invalid_or_repeat_target"] += 1
                        continue
                    audit["first_attempt_targets"] += 1
                    if len(history) < 20:
                        audit["excluded_short_history"] += 1
                        continue
                    if not any(h["course_id"] != course for h in history):
                        audit["excluded_no_other_course_before_target"] += 1
                        continue
                    feat = features_from_history(history, dt, course)
                    def ordered_tail(events):
                        return [(h["target"],
                                 math.log1p(max(0.0, (dt - h["dt"]).total_seconds() / 86400)),
                                 int(h["course_id"] == course))
                                for h in events[-20:][::-1]]
                    row = {"user_id": user, "time": time, "problem_id": pid,
                           "course_id": course, "target": label,
                           "prior_answers": len(history),
                           "sequence_last20_all": ordered_tail(history),
                           "sequence_last20_same": ordered_tail([h for h in history if h["course_id"] == course]),
                           **feat}
                    rows.append(row)
                    if example is None:
                        example = {"user_id": user, "time": time, "target": label,
                                   "problem_id": pid, "course_id": course,
                                   "previous_events": [{k: h[k] for k in ("time", "problem_id", "course_id", "target")}
                                                       for h in history]}
            for event in block:
                pid = event.get("problem_id")
                seen.add(pid)
                course = courses.get(pid)
                label = event.get("is_correct")
                if time and course and label in (0, 1):
                    history.append({"time": time, "dt": dt, "problem_id": pid,
                                    "course_id": course, "target": label})
            pos = end
    audit["selected_targets"] = len(rows)
    audit["selected_users"] = len({r["user_id"] for r in rows})
    return rows, example, dict(audit)


def user_split(rows, seed=SEED):
    users = sorted({r["user_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(users)
    test_users = set(users[::4])
    train = np.array([r["user_id"] not in test_users for r in rows])
    assert set(r["user_id"] for r, keep in zip(rows, train) if keep).isdisjoint(test_users)
    return train


def task_prior(rows, train, alpha=20.0):
    labels = np.array([r["target"] for r in rows], dtype=float)
    global_rate = float(labels[train].mean())
    total_train = int(train.sum())
    total_correct = float(labels[train].sum())
    sums = Counter()
    counts = Counter()
    for row, is_train in zip(rows, train):
        if is_train:
            pid = row["problem_id"]
            sums[pid] += row["target"]
            counts[pid] += 1
    prior = np.empty(len(rows))
    for i, row in enumerate(rows):
        pid = row["problem_id"]
        # Leave-one-out on training rows avoids using the row's own label.
        n = counts[pid] - int(train[i])
        s = sums[pid] - (row["target"] if train[i] else 0)
        background_rate = ((total_correct - row["target"]) / (total_train - 1)
                           if train[i] else global_rate)
        prior[i] = (s + alpha * background_rate) / (n + alpha)
    return prior, global_rate


def make_matrix(rows, train, prior, variant):
    courses = sorted({r["course_id"] for r, keep in zip(rows, train) if keep})
    numeric = NUMERIC_SAME + (NUMERIC_OTHER if variant == "all" else ())
    x = np.empty((len(rows), 2 + len(numeric) + len(courses)), dtype=float)
    x[:, 0] = 1.0
    x[:, 1] = prior
    for j, name in enumerate(numeric, start=2):
        x[:, j] = [r[name] for r in rows]
    for j, course in enumerate(courses, start=2 + len(numeric)):
        x[:, j] = [r["course_id"] == course for r in rows]
    # Standardize numeric features using training rows only. Course indicators stay binary.
    for j in range(1, 2 + len(numeric)):
        mean = x[train, j].mean()
        std = x[train, j].std()
        x[:, j] = (x[:, j] - mean) / max(std, 1e-8)
    return x


def fit_logistic(x, y, train, penalty=10.0, iterations=35):
    a = x[train]
    b = y[train]
    beta = np.zeros(a.shape[1])
    reg = np.eye(a.shape[1]) * penalty
    reg[0, 0] = 1e-8
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(a @ beta, -35, 35)))
        w = np.maximum(p * (1 - p), 1e-6)
        h = (a.T * w) @ a + reg
        g = a.T @ (p - b) + reg @ beta
        delta = np.linalg.solve(h, g)
        beta -= delta
        if np.max(np.abs(delta)) < 1e-7:
            break
    return 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -35, 35)))


def losses(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def auc(y, p):
    # Mann-Whitney statistic with proper tie handling.
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(p)
    sorted_p = p[order]
    sorted_y = y[order]
    rank_sum = 0.0
    i = 0
    while i < len(y):
        j = i + 1
        while j < len(y) and sorted_p[j] == sorted_p[i]:
            j += 1
        rank_sum += sorted_y[i:j].sum() * (i + 1 + j) / 2
        i = j
    return float((rank_sum - n1 * (n1 + 1) / 2) / (n0 * n1))


def summarize(rows, train, predictions):
    idx = np.flatnonzero(~train)
    y = np.array([r["target"] for r in rows], dtype=float)
    metrics = {}
    for name, p in predictions.items():
        metrics[name] = {"logloss": float(losses(y[idx], p[idx]).mean()),
                         "brier": float(np.mean((y[idx] - p[idx]) ** 2)),
                         "auc": auc(y[idx], p[idx])}
    delta = losses(y[idx], predictions["all"][idx]) - losses(y[idx], predictions["same"][idx])
    by_user = defaultdict(list)
    for i, d in zip(idx, delta):
        by_user[rows[i]["user_id"]].append(float(d))
    units = [(sum(v), len(v)) for v in by_user.values()]
    rng = random.Random(SEED)
    units = np.asarray(units)
    boot = []
    for _ in range(2000):
        draws = [rng.randrange(len(units)) for _ in range(len(units))]
        estimates = units[draws].sum(axis=0)
        boot.append(estimates[0] / estimates[1])
    by_course = {}
    for course in sorted({rows[i]["course_id"] for i in idx}):
        j = np.array([i for i in idx if rows[i]["course_id"] == course])
        if len(j) >= 20:
            by_course[course] = {"n": len(j), "same_logloss": float(losses(y[j], predictions["same"][j]).mean()),
                                 "all_logloss": float(losses(y[j], predictions["all"][j]).mean())}
    macro = {name: float(np.mean([values[f"{name}_logloss"] for values in by_course.values()]))
             for name in ("same", "all")}
    return metrics, {"delta_all_minus_same_logloss": float(delta.mean()),
                     "user_bootstrap_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
                     "test_users": len(by_user), "test_targets": len(idx),
                     "train_users": len({r["user_id"] for r, keep in zip(rows, train) if keep}),
                     "train_targets": int(train.sum()), "courses_with_20_test_targets": by_course,
                     "macro_logloss_on_courses_with_20_test_targets": macro}


def run(problem_path, sequence_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, example, audit = build_targets(problem_path, sequence_path)
    if len(rows) < 100:
        raise ValueError("Too few eligible targets")
    train = user_split(rows)
    y = np.array([r["target"] for r in rows], dtype=float)
    prior, global_rate = task_prior(rows, train)
    predictions = {"task_prior": prior}
    for variant in ("same", "all"):
        x = make_matrix(rows, train, prior, variant)
        predictions[variant] = fit_logistic(x, y, train)
    metrics, contrast = summarize(rows, train, predictions)
    with (output_dir / "moocradar_rq2_predictions.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(("user_id", "time", "problem_id", "course_id", "target", "split",
                         "prior_answers", "same_n", "other_n", "task_prior_p", "same_p", "all_p"))
        for i, row in enumerate(rows):
            writer.writerow((row["user_id"], row["time"], row["problem_id"], row["course_id"], row["target"],
                             "train" if train[i] else "test", row["prior_answers"], row["same_n"], row["other_n"],
                             predictions["task_prior"][i], predictions["same"][i], predictions["all"][i]))
    report = {"problem_sha256": sha256(problem_path), "sequence_sha256": sha256(sequence_path),
              "selection": audit, "train_global_correct_rate": global_rate,
              "metrics_on_same_test_targets": metrics, "paired_contrast": contrast,
              "protocol": {"split": "25% users test; seed 42", "history": "strictly earlier timestamps",
                           "target": "first attempt, attempts=1 and first user-problem occurrence",
                           "eligibility": ">=20 prior valid answers and >=1 prior answer in other course",
                           "task_prior": "smoothed train-only; leave-one-out task and global rates for training rows",
                           "same": "task prior + target course + prior same-course summary",
                           "all": "same features + prior other-course summary"},
              "sample_user_dictionary": {example["user_id"]: [(example["time"], example["target"], example["previous_events"])]}}
    (output_dir / "moocradar_rq2_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_user_dictionary"}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(*sys.argv[1:])

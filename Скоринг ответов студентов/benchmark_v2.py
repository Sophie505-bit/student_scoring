"""Five matched public baselines; EdNet uses the pinned regions cohort.

Run: python benchmark_v2.py benchmark_inputs.csv.gz regions_inputs.npz output_dir
"""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ednet_protocol import auc_midrank, crossfit_question_difficulty


def load_inputs(old_path, ednet_path):
    groups = defaultdict(lambda: defaultdict(list))
    with gzip.open(old_path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["dataset"] == "EdNet":
                continue  # The old EdNet cohort is a different sample.
            name = row["dataset"]
            for key, value in (("user", row["student"]), ("question", row["item"]),
                               ("count", int(row["prior_count"])),
                               ("target", int(float(row["target"])))):
                groups[name][key].append(value)
    with np.load(ednet_path) as data:
        groups["EdNet_regions"] = {"user": data["user"], "question": data["question"],
                                    "count": data["prior_answers"], "target": data["target"]}
    return {name: {key: np.asarray(value) for key, value in d.items()}
            for name, d in groups.items()}


def logistic(x, y, train, test):
    beta = np.zeros(x.shape[1], dtype=float)
    xt, yt = x[train], y[train]
    penalty = np.diag([0.0] + [1.0] * (x.shape[1] - 1))
    for _ in range(40):
        p = 1 / (1 + np.exp(np.clip(-xt @ beta, -40, 40)))
        h = (xt.T * (p * (1 - p))) @ xt + penalty
        step = np.linalg.solve(h, xt.T @ (p - yt) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(np.clip(-x[test] @ beta, -40, 40)))


def bin_ids(x):
    return (np.digitize(x[:, 1], np.log1p([1, 5, 20, 100])) * 10
            + np.digitize(x[:, 2], [-2, -1, 0, 1, 2]))


def predict(data, train, test):
    y = data["target"].astype(float)
    prior = crossfit_question_difficulty(data, train, folds=5, seed=2026)
    p0 = float(y[train].mean())
    x = np.column_stack((np.ones(len(y)), np.log1p(data["count"]),
                         np.log(np.clip(prior, 1e-6, 1 - 1e-6) /
                                (1 - np.clip(prior, 1e-6, 1 - 1e-6)))))
    bins_train, bins_test = bin_ids(x[train]), bin_ids(x[test])
    hist = ((np.bincount(bins_train, weights=y[train], minlength=50) + 20 * p0)
            / (np.bincount(bins_train, minlength=50) + 20))
    logp = []
    for outcome in (0, 1):
        group = x[train & (y == outcome), 1:]
        var = group.var(axis=0).clip(0.05)
        logp.append(np.log(len(group) / train.sum())
                    - 0.5 * (np.log(var) + (x[test, 1:] - group.mean(axis=0)) ** 2
                             / var).sum(axis=1))
    return {"global": np.full(test.sum(), p0), "item": prior[test],
            "logistic": logistic(x, y, train, test), "histogram": hist[bins_test],
            "gaussian_nb": 1 / (1 + np.exp(np.clip(logp[0] - logp[1], -50, 50)))}


def run(old_path, ednet_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics, per_user = [], []
    for dataset, data in load_inputs(old_path, ednet_path).items():
        y = data["target"].astype(int)
        users = np.unique(data["user"])
        shuffled = np.random.default_rng(42).permutation(users)
        user_fold = {u: i % 3 for i, u in enumerate(shuffled)}
        fold_id = np.asarray([user_fold[u] for u in data["user"]])
        for fold in range(3):
            test = fold_id == fold
            train = ~test
            assert not (set(data["user"][test]) & set(data["user"][train]))
            preds = predict(data, train, test)
            held_users, inverse = np.unique(data["user"][test], return_inverse=True)
            counts = np.bincount(inverse)
            for model, p in preds.items():
                p = np.clip(p, 1e-7, 1 - 1e-7)
                yy = y[test]
                loss = -(yy * np.log(p) + (1 - yy) * np.log1p(-p))
                brier = (yy - p) ** 2
                metrics.append({"dataset": dataset, "fold": fold, "model": model,
                                "targets": len(yy), "students": len(held_users),
                                "logloss": float(loss.mean()), "brier": float(brier.mean()),
                                "auc": auc_midrank(yy, p)})
                sums = np.bincount(inverse, weights=loss)
                for u, n, s in zip(held_users, counts, sums):
                    per_user.append({"dataset": dataset, "fold": fold, "student": u,
                                     "model": model, "targets": int(n), "loss_sum": float(s)})
            print(dataset, fold, len(held_users), int(test.sum()), flush=True)
    for name, rows in (("metrics.csv", metrics), ("student_loss_sums.csv", per_user)):
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"datasets": sorted({r["dataset"] for r in metrics}),
               "models": ["global", "item", "logistic", "histogram", "gaussian_nb"],
               "outer_split": "3 disjoint student folds within each dataset",
               "item_difficulty_fit": "5-fold crossfit by student on outer train; full outer train for test",
               "ednet_source": str(ednet_path), "old_ednet_rows_discarded": True}
    (output / "protocol.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")


if __name__ == "__main__":
    run(*sys.argv[1:4])

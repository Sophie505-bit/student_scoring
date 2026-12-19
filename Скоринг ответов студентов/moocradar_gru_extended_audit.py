"""Audit paired predictions and bootstrap student-cluster logloss differences."""

import csv
import gzip
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "Результаты MoocRadar RQ2" / "Устойчивость"
RESULT = ROOT / "GRU дополнительные эпохи"
KEY = ("seed", "user_id", "time", "problem_id", "course_id")
COMPARISONS = (
    ("gru_all_minus_gru_same", "gru_all_ensemble", "gru_same_ensemble"),
    ("gru_all_minus_summary_all", "gru_all_ensemble", "summary_all_p"),
    ("gru_all_minus_ordered_all", "gru_all_ensemble", "ordered_all_p"),
)


def loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def audit():
    with (ROOT / "stability_metrics.csv").open(encoding="utf-8", newline="") as file:
        baseline_metrics = {(int(row["seed"]), row["model"]): row
                            for row in csv.DictReader(file)}
    with (RESULT / "comparison.csv").open(encoding="utf-8", newline="") as file:
        comparison = list(csv.DictReader(file))
    expanded = []
    for row in comparison:
        ordered = float(baseline_metrics[int(row["seed"]), "ordered_all"]["logloss"])
        expanded.append({**row, "ordered_all": ordered,
                         "gru_all_minus_ordered_all": float(row["gru_all_ensemble"]) - ordered})
    with (RESULT / "full_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=expanded[0].keys())
        writer.writeheader()
        writer.writerows(expanded)
    with (ROOT / "stability_predictions.csv").open(encoding="utf-8", newline="") as file:
        baseline = list(csv.DictReader(file))
    with gzip.open(RESULT / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as file:
        prediction = list(csv.DictReader(file))
    base = {tuple(row[k] for k in KEY): row for row in baseline}
    assert len(base) == len(baseline) == 22442
    models = defaultdict(dict)
    for row in prediction:
        key = tuple(row[k] for k in KEY)
        assert key in base and row["target"] == base[key]["target"]
        assert row["model"] not in models[key]
        models[key][row["model"]] = float(row["probability"])
    assert len(models) == len(base)
    assert all(len(value) == 8 for value in models.values())
    output = []
    for seed in range(42, 47):
        rows = [r for key, r in base.items() if key[0] == str(seed)]
        rng = np.random.default_rng(9000 + seed)
        users = sorted({r["user_id"] for r in rows})
        user_index = {user: i for i, user in enumerate(users)}
        count = np.bincount([user_index[r["user_id"]] for r in rows], minlength=len(users))
        y = np.asarray([int(r["target"]) for r in rows])
        keys = [tuple(r[k] for k in KEY) for r in rows]
        assert len(users) == 82 and len(rows) == sum(count)
        for name, left, right in COMPARISONS:
            p_left = [models[key][left] for key in keys]
            p_right = ([models[key][right] for key in keys] if right.startswith("gru_")
                       else [r[right] for r in rows])
            delta = loss(y, p_left) - loss(y, p_right)
            user_sums = np.bincount([user_index[r["user_id"]] for r in rows],
                                    weights=delta, minlength=len(users))
            sampled = rng.integers(0, len(users), size=(2000, len(users)))
            estimates = user_sums[sampled].sum(axis=1) / count[sampled].sum(axis=1)
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            output.append({"seed": seed, "comparison": name, "test_users": len(users),
                           "test_targets": len(rows), "delta_logloss": float(delta.mean()),
                           "cluster_bootstrap_low": float(lo), "cluster_bootstrap_high": float(hi)})
    with (RESULT / "paired_bootstrap.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    archive_path = RESULT / "moocradar_gru_extended_results.zip"
    with zipfile.ZipFile(archive_path, "a", zipfile.ZIP_DEFLATED) as archive:
        present = set(archive.namelist())
        for name in ("full_comparison.csv", "paired_bootstrap.csv"):
            if name not in present:
                archive.write(RESULT / name, name)
    print("Aligned", len(base), "test rows and", len(prediction), "GRU prediction rows")
    for row in output:
        print(row)


if __name__ == "__main__":
    audit()

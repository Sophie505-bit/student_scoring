"""Audit three ViBe initializations on identical test targets and student clusters."""

import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
import numpy as np

HERE = Path(__file__).parent
SEEDS = (42, 43, 44)
MODELS = (("answer", "gru"), ("mixed", "gru"),
          ("answer", "perseus_bert"), ("mixed", "perseus_bert"))
PAIRS = (("mixed/gru", "answer/gru"),
         ("mixed/perseus_bert", "answer/perseus_bert"),
         ("answer/perseus_bert", "answer/gru"),
         ("mixed/perseus_bert", "mixed/gru"),
         ("mixed/gru", "tabular_video"),
         ("mixed/perseus_bert", "tabular_video"))


def read_predictions(path, grouped=False):
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = row["mode"] + "/" + row["backbone"] if grouped else "tabular_video"
            index = int(row["row_index"])
            group = result.setdefault(key, {})
            assert index not in group
            identity = (int(row["user_id"]), int(row["offering_id"]),
                        int(row["question_id"]), float(row["target_day"]),
                        int(row["target"]))
            group[index] = (identity, float(row["probability"]))
    return result


def loss(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def interval(difference, user_inverse, student_count):
    sums = np.bincount(user_inverse, weights=difference, minlength=student_count)
    counts = np.bincount(user_inverse, minlength=student_count)
    samples = np.random.default_rng(2026).integers(student_count, size=(2000, student_count))
    boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return float(difference.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = HERE / "Повторные запуски"
    baseline = read_predictions(HERE / "Табличный контроль с видео" / "predictions.csv.gz")
    reference = baseline["tabular_video"]
    indexes = sorted(reference)
    ids = [reference[i][0] for i in indexes]
    users = np.array([v[0] for v in ids])
    y = np.array([v[4] for v in ids], np.float64)
    students, user_inverse = np.unique(users, return_inverse=True)
    baseline_loss = loss(y, [reference[i][1] for i in indexes])
    all_losses = {}
    metric_rows = []
    protocols = {}
    for seed in SEEDS:
        run = output / f"seed_{seed}"
        protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
        assert protocol["seed"] == seed and protocol["pilot_users"] == 0
        assert protocol["unseen_category_policy"].startswith("question, course")
        assert protocol["split"]["test"]["targets"] == len(indexes)
        protocols[seed] = protocol
        with (run / "metrics.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert {(r["mode"], r["backbone"]) for r in rows} == set(MODELS)
        for row in rows:
            metric_rows.append({"seed": seed, **row})
        groups = read_predictions(run / "predictions.csv.gz", grouped=True)
        assert set(groups) == {"/".join(m) for m in MODELS}
        for model, records in groups.items():
            assert sorted(records) == indexes
            assert all(records[i][0] == identity for i, identity in zip(indexes, ids)), (seed, model)
            all_losses[(seed, model)] = loss(y, [records[i][1] for i in indexes])
    assert len({p["input_sha256"] for p in protocols.values()}) == 1
    assert len({p["max_epoch"] for p in protocols.values()}) == 1
    assert len({tuple(p["learning_rates"]) for p in protocols.values()}) == 1
    per_seed = []
    averaged = []
    for candidate, reference_name in PAIRS:
        differences = []
        for seed in SEEDS:
            candidate_loss = all_losses[(seed, candidate)]
            reference_loss = (baseline_loss if reference_name == "tabular_video"
                              else all_losses[(seed, reference_name)])
            difference = candidate_loss - reference_loss
            differences.append(difference)
            delta, lo, hi = interval(difference, user_inverse, len(students))
            per_seed.append({"seed": seed, "candidate": candidate,
                             "reference": reference_name, "delta_logloss": delta,
                             "ci_low": lo, "ci_high": hi,
                             "test_targets": len(indexes), "test_students": len(students)})
        mean_difference = np.mean(differences, axis=0)
        delta, lo, hi = interval(mean_difference, user_inverse, len(students))
        averaged.append({"candidate": candidate, "reference": reference_name,
                         "mean_seed_delta_logloss": delta,
                         "ci_low_students": lo, "ci_high_students": hi,
                         "minimum_seed_delta": float(min(d.mean() for d in differences)),
                         "maximum_seed_delta": float(max(d.mean() for d in differences)),
                         "test_targets": len(indexes), "test_students": len(students),
                         "model_seeds": len(SEEDS)})
    write_csv(output / "metrics_by_seed.csv", metric_rows)
    write_csv(output / "paired_by_seed.csv", per_seed)
    write_csv(output / "paired_mean_seed.csv", averaged)
    (output / "audit.json").write_text(json.dumps({
        "seeds": SEEDS, "input_sha256": protocols[42]["input_sha256"],
        "max_epoch": protocols[42]["max_epoch"],
        "learning_rates": protocols[42]["learning_rates"],
        "test_targets": len(indexes), "test_students": len(students),
        "bootstrap": "2000 percentile resamples of students, averaging per-target losses across model seeds before resampling; seed 2026",
        "warning": "shared test students across seeds; CI describes student sampling, while seed range is reported separately"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in averaged:
        print(row)


if __name__ == "__main__":
    main()

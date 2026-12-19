"""Join corrected EdNet RQ1 and architecture runs on identical target keys."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ednet_protocol import auc_midrank


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def grouped_predictions(path):
    result = defaultdict(dict)
    identity = {}
    for row in read(path):
        i = int(row["index"])
        key = (row["user_id"], row["time_ms"], row["question_id"], row["target"])
        if i in identity and identity[i] != key:
            raise ValueError(f"different target identity for row {i}")
        identity[i] = key
        pair = (row["model"], int(row["start"]))
        if pair in result[i]:
            raise ValueError(f"duplicate prediction {i} {pair}")
        result[i][pair] = float(row["probability"])
    return result, identity


def mean_model(grouped, indices, model):
    starts = (0,) if model in ("logistic_base",) else (0, 1)
    return np.asarray([np.mean([grouped[i][model, start] for start in starts])
                       for i in indices])


def interval(delta, users, seed):
    unique, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(unique), size=(3000, len(unique)))
    estimates = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(estimates, [0.025, 0.975]).tolist(), len(unique)


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(rq1_root, architecture_root, unified_path, output_dir):
    rq1_root, architecture_root, output = map(Path, (rq1_root, architecture_root, output_dir))
    output.mkdir(parents=True, exist_ok=True)
    with np.load(unified_path) as data:
        event_time = data["event_time"]
        length = data["length"]
    metrics, contrasts, ties = [], [], []
    models = ("logistic_base", "logistic_event_aggregates", "submit_only",
              "heterogeneous", "heterogeneous_no_item", "gru", "perseus_bert")
    pairs = (("heterogeneous", "submit_only"),
             ("heterogeneous_no_item", "submit_only"),
             ("heterogeneous", "heterogeneous_no_item"),
             ("logistic_event_aggregates", "logistic_base"),
             ("gru", "logistic_base"), ("perseus_bert", "gru"),
             ("perseus_bert", "logistic_base"))
    for seed in (42, 43, 44):
        r, identity = grouped_predictions(rq1_root / f"seed_{seed}" / "predictions.csv")
        no_item, identity_no = grouped_predictions(
            rq1_root / "no_item" / f"seed_{seed}" / "predictions.csv")
        arch, identity_arch = grouped_predictions(
            architecture_root / f"seed_{seed}" / "predictions.csv")
        indices = sorted(identity)
        if set(indices) != set(identity_no) or set(indices) != set(identity_arch):
            raise ValueError(f"target index mismatch at seed {seed}")
        if any(identity[i] != identity_no[i] or identity[i] != identity_arch[i]
               for i in indices):
            raise ValueError(f"target identity mismatch at seed {seed}")
        aggregate = {int(row["index"]): row for row in read(
            rq1_root.parent / "RQ1" / "aggregate" / "aggregate_predictions.csv")
                     if int(row["seed"]) == seed}
        if set(indices) != set(aggregate):
            raise ValueError(f"aggregate target mismatch at seed {seed}")
        y = np.asarray([int(identity[i][3]) for i in indices])
        users = np.asarray([identity[i][0] for i in indices])
        p = {m: mean_model(r, indices, m) for m in
             ("logistic_base", "submit_only", "heterogeneous")}
        p["heterogeneous_no_item"] = mean_model(no_item, indices, "heterogeneous_no_item")
        p["logistic_event_aggregates"] = np.asarray(
            [float(aggregate[i]["probability"]) for i in indices])
        for model in ("gru", "perseus_bert"):
            p[model] = mean_model(arch, indices, model)
        # Both independent runs fit the same simple model on the same features.
        if not np.allclose(p["logistic_base"], mean_model(arch, indices, "logistic_base"), atol=1e-5):
            raise ValueError(f"logistic predictions differ at seed {seed}")
        for model in models:
            probability = p[model]
            metrics.append({"seed": seed, "model": model, "targets": len(indices),
                            "students": len(np.unique(users)),
                            "logloss": float(loss(y, probability).mean()),
                            "brier": float(np.mean((y - probability) ** 2)),
                            "auc": auc_midrank(y, probability)})
        for left, right in pairs:
            delta = loss(y, p[left]) - loss(y, p[right])
            ci, n = interval(delta, users, 2027 + seed)
            contrasts.append({"seed": seed, "left": left, "right": right,
                              "targets": len(indices), "students": n,
                              "delta_logloss": float(delta.mean()),
                              "bootstrap_low": ci[0], "bootstrap_high": ci[1]})
        has_tie = np.asarray([len(set(event_time[i, :int(length[i])])) < int(length[i])
                              for i in indices])
        for left, right in (("heterogeneous", "submit_only"), ("perseus_bert", "gru")):
            delta = loss(y, p[left]) - loss(y, p[right])
            for label, mask in (("ties", has_tie), ("no_ties", ~has_tie)):
                ci, n = interval(delta[mask], users[mask], 3000 + seed + int(label == "ties"))
                ties.append({"seed": seed, "group": label, "left": left, "right": right,
                             "targets": int(mask.sum()), "students": n,
                             "delta_logloss": float(delta[mask].mean()),
                             "bootstrap_low": ci[0], "bootstrap_high": ci[1]})
        print("audited", seed, len(indices), flush=True)
    write(output / "metrics.csv", metrics)
    write(output / "contrasts.csv", contrasts)
    write(output / "tie_subgroups.csv", ties)
    summary = {"macro_split_logloss": {m: float(np.mean([r["logloss"] for r in metrics
                                                            if r["model"] == m])) for m in models},
               "caution": "Student splits overlap; means over splits are descriptive. All intervals are within-split student-cluster bootstraps."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:5])

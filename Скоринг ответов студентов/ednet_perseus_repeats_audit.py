"""Audit EdNet repeat predictions and compute student-cluster uncertainty."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ednet_heterogeneous_pilot import auc, brier, logloss


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def audit_seed(folder, seed):
    rows = read_rows(folder / "predictions.csv")
    grouped = defaultdict(list)
    identities = {}
    for row in rows:
        key = (int(row["index"]), row["model"])
        grouped[key].append((int(row["start"]), float(row["probability"])))
        identity = (row["user_id"], row["time_ms"], row["question_id"], row["target"])
        if key[0] in identities:
            assert identities[key[0]] == identity
        identities[key[0]] = identity
    models = ("logistic_base", "gru", "perseus_bert")
    indices = sorted(identities)
    assert len(indices) == json.loads((folder / "protocol.json").read_text())["test_targets"]
    p = {}
    for model in models:
        assert all((i, model) in grouped for i in indices)
        expected = [0] if model == "logistic_base" else [0, 1]
        assert all(sorted(s for s, _ in grouped[i, model]) == expected for i in indices)
        p[model] = np.asarray([np.mean([v for _, v in grouped[i, model]]) for i in indices])
    y = np.asarray([int(identities[i][3]) for i in indices])
    users = np.asarray([identities[i][0] for i in indices])
    unique = np.unique(users)
    metrics = {m: {"logloss": logloss(y, p[m]), "brier": brier(y, p[m]),
                   "auc": auc(y, p[m])} for m in models}
    rng = np.random.default_rng(20261216 + seed)
    clusters = [np.flatnonzero(users == u) for u in unique]
    contrasts = {}
    for left, right in (("perseus_bert", "gru"),
                        ("perseus_bert", "logistic_base"),
                        ("gru", "logistic_base")):
        clipped_left = np.clip(p[left], 1e-7, 1 - 1e-7)
        clipped_right = np.clip(p[right], 1e-7, 1 - 1e-7)
        d = (-y*np.log(clipped_left) - (1-y)*np.log1p(-clipped_left)) - (
            -y*np.log(clipped_right) - (1-y)*np.log1p(-clipped_right))
        draws = np.empty(2000)
        for k in range(len(draws)):
            chosen = rng.integers(len(clusters), size=len(clusters))
            total = sum(d[clusters[j]].sum() for j in chosen)
            count = sum(len(clusters[j]) for j in chosen)
            draws[k] = total / count
        contrasts[f"{left}_minus_{right}"] = {
            "delta_logloss": float(d.mean()),
            "student_bootstrap_95": np.quantile(draws, [.025, .975]).tolist(),
        }
    return {"seed": seed, "test_targets": len(indices), "test_students": len(unique),
            "metrics": metrics, "contrasts": contrasts}


def main(root, old_audit, output):
    root = Path(root)
    prior = json.loads(Path(old_audit).read_text(encoding="utf-8"))
    results = [{"seed": 42, "test_targets": prior["test_targets"],
                "test_students": prior["test_students"],
                "metrics": prior["metrics"],
                "contrasts": {
                    "perseus_bert_minus_gru": prior["comparisons"]["perseus_bert_minus_gru"],
                    "perseus_bert_minus_logistic_base": prior["comparisons"]["perseus_bert_minus_logistic_base"],
                }}]
    for seed in (43, 44):
        results.append(audit_seed(root / f"seed_{seed}", seed))
    models = ("logistic_base", "gru", "perseus_bert")
    rows = [{"seed": r["seed"], "test_targets": r["test_targets"], "model": model,
             **r["metrics"][model]} for r in results for model in models]
    with open(Path(output) / "summary.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    macro = {m: {measure: float(np.mean([r["metrics"][m][measure] for r in results]))
                 for measure in ("logloss", "brier", "auc")} for m in models}
    wins = {"perseus_vs_gru": sum(r["metrics"]["perseus_bert"]["logloss"] < r["metrics"]["gru"]["logloss"] for r in results),
            "perseus_vs_logistic": sum(r["metrics"]["perseus_bert"]["logloss"] < r["metrics"]["logistic_base"]["logloss"] for r in results)}
    result = {"splits": results, "macro_split_means": macro, "wins": wins,
              "caution": "Overlapping student splits, not independent datasets. Seed 42 ran in prior environment; seeds 43-44 in torch 2.15.0 CPU."}
    (Path(output) / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"macro_split_means": macro, "wins": wins}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])

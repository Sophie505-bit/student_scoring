"""Repeat the fixed EdNet RQ1 protocol on new student splits.

Usage: python ednet_heterogeneous_repeats.py inputs.npz output_dir 43 44
The earlier seed 42 predictions are preserved and combined by the audit script.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ednet_heterogeneous_pilot import (
    BATCH, HIDDEN, MAX_EPOCH, STARTS, auc, base_features, brier,
    logistic, logloss, train_predict, write_csv,
)

MODES = ("submit_only", "heterogeneous")


def run_one(data, input_path, output_root, seed):
    users = np.unique(data["user"])
    np.random.default_rng(seed).shuffle(users)
    test_users = set(users[::5])
    val_users = set(users[1::5])
    test = np.isin(data["user"], list(test_users))
    val = np.isin(data["user"], list(val_users))
    inner = ~(test | val)
    outer = ~test
    assert min(inner.sum(), val.sum(), test.sum()) > 0
    base_inner = base_features(data, inner)
    base_outer = base_features(data, outer)
    folder = Path(output_root) / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    validation, metrics, predictions = [], [], []
    for mode in MODES:
        curve = train_predict(data, base_inner, inner, val, mode, MAX_EPOCH, 4242, True)
        for epoch, _, value in curve:
            validation.append({"model": mode, "epoch": epoch, "validation_logloss": value})
        chosen = min(curve, key=lambda x: x[2])[0]
        print("selected", seed, mode, chosen, min(x[2] for x in curve), flush=True)
        for start in STARTS:
            p = train_predict(data, base_outer, outer, test, mode, chosen, 5000 + start)[-1][1]
            y = data["target"][test]
            metrics.append({"model": mode, "start": start, "selected_epoch": chosen,
                            "test_targets": len(y), "logloss": logloss(y, p),
                            "brier": brier(y, p), "auc": auc(y, p)})
            for idx, probability in zip(np.flatnonzero(test), p):
                predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                                    "time_ms": int(data["time"][idx]), "question_id": str(data["question"][idx]),
                                    "target": int(data["target"][idx]), "model": mode,
                                    "start": start, "probability": float(probability)})
            print("tested", seed, mode, start, metrics[-1]["logloss"], flush=True)
    p = logistic(data, base_outer, outer, test)
    y = data["target"][test]
    metrics.append({"model": "logistic_base", "start": 0, "selected_epoch": 0,
                    "test_targets": len(y), "logloss": logloss(y, p),
                    "brier": brier(y, p), "auc": auc(y, p)})
    for idx, probability in zip(np.flatnonzero(test), p):
        predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                            "time_ms": int(data["time"][idx]), "question_id": str(data["question"][idx]),
                            "target": int(data["target"][idx]), "model": "logistic_base",
                            "start": 0, "probability": float(probability)})
    write_csv(folder / "validation.csv", validation)
    write_csv(folder / "metrics.csv", metrics)
    write_csv(folder / "predictions.csv", predictions)
    protocol = {"seed": seed, "students": len(users), "validation_students": len(val_users),
                "test_students": len(test_users), "inner_train_targets": int(inner.sum()),
                "validation_targets": int(val.sum()), "outer_train_targets": int(outer.sum()),
                "test_targets": int(test.sum()), "max_epoch": MAX_EPOCH, "batch": BATCH,
                "hidden": HIDDEN, "starts": STARTS,
                "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest()}
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("logistic", seed, metrics[-1]["logloss"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    input_path, output_root = sys.argv[1:3]
    data = np.load(input_path)
    for seed in map(int, sys.argv[3:]):
        run_one(data, input_path, output_root, seed)


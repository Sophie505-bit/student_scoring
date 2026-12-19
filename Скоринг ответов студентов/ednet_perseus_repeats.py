"""Repeat the matched GRU/Perseus comparison on held-out EdNet students.

Usage: python ednet_perseus_repeats.py unified.npz output_dir 43 44
Seed 42 is the separately saved pilot and is not retrained here.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ednet_heterogeneous_pilot import auc, base_features, brier, logistic, logloss
from ednet_perseus_vs_gru import (
    BATCH, DIM, LR, MAX_EPOCH, STARTS, fit, write_csv,
)


def run_one(data, input_hash, output_root, seed):
    users = np.unique(data["user"])
    np.random.default_rng(seed).shuffle(users)
    test_users = set(users[::5])
    val_users = set(users[1::5])
    test = np.isin(data["user"], list(test_users))
    val = np.isin(data["user"], list(val_users))
    inner = ~(test | val)
    outer = ~test
    assert not (test & val).any()
    assert min(inner.sum(), val.sum(), test.sum()) > 0
    base_inner = base_features(data, inner)
    base_outer = base_features(data, outer)
    folder = Path(output_root) / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    validation, metrics, predictions = [], [], []
    indices = np.flatnonzero(test)
    y = data["target"][test]
    for backbone in ("gru", "perseus_bert"):
        curve = fit(data, base_inner, inner, val, backbone, MAX_EPOCH, 4242, curve=True)
        for epoch, _, value in curve:
            validation.append({"model": backbone, "epoch": epoch,
                               "validation_logloss": value})
        chosen = min(curve, key=lambda x: x[2])[0]
        print("selected", seed, backbone, chosen, flush=True)
        for start in STARTS:
            p = fit(data, base_outer, outer, test, backbone, chosen, 5000 + start)[-1][1]
            metrics.append({"model": backbone, "start": start, "selected_epoch": chosen,
                            "test_targets": len(y), "logloss": logloss(y, p),
                            "brier": brier(y, p), "auc": auc(y, p)})
            for idx, prob in zip(indices, p):
                predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                                    "time_ms": int(data["target_time"][idx]),
                                    "question_id": str(data["question"][idx]),
                                    "target": int(data["target"][idx]), "model": backbone,
                                    "start": start, "probability": float(prob)})
            print("tested", seed, backbone, start, metrics[-1]["logloss"], flush=True)
    p = logistic(data, base_outer, outer, test)
    metrics.append({"model": "logistic_base", "start": 0, "selected_epoch": 0,
                    "test_targets": len(y), "logloss": logloss(y, p),
                    "brier": brier(y, p), "auc": auc(y, p)})
    for idx, prob in zip(indices, p):
        predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                            "time_ms": int(data["target_time"][idx]),
                            "question_id": str(data["question"][idx]),
                            "target": int(data["target"][idx]), "model": "logistic_base",
                            "start": 0, "probability": float(prob)})
    write_csv(folder / "validation.csv", validation)
    write_csv(folder / "metrics.csv", metrics)
    write_csv(folder / "predictions.csv", predictions)
    protocol = {"seed": seed, "input_sha256": input_hash,
                "torch_version": torch.__version__, "numpy_version": np.__version__,
                "students": len(users), "inner_train_students": int(len(users)-len(test_users)-len(val_users)),
                "validation_students": len(val_users), "test_students": len(test_users),
                "inner_train_targets": int(inner.sum()), "validation_targets": int(val.sum()),
                "outer_train_targets": int(outer.sum()), "test_targets": int(test.sum()),
                "max_epoch": MAX_EPOCH, "batch": BATCH, "dim": DIM,
                "learning_rate": LR, "starts": STARTS,
                "same_event_encoders": True, "same_history_and_target_context": True,
                "selected_epoch_by_validation": True, "full_perseus_pipeline": False}
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("logistic", seed, metrics[-1]["logloss"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    input_path, output_root = sys.argv[1:3]
    with np.load(input_path) as archive:
        data = {key: archive[key] for key in archive.files}
    input_hash = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
    for seed in map(int, sys.argv[3:]):
        run_one(data, input_hash, output_root, seed)

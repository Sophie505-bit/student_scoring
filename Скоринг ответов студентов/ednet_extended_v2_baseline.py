"""Reproduce the alternative 636-log EdNet cohort with corrected features."""

import json
import sys
from pathlib import Path

import numpy as np

from ednet_heterogeneous_pilot import auc, base_features, brier, logistic, logloss


def run(input_path, output_path):
    with np.load(input_path) as archive:
        data = {key: archive[key] for key in archive.files}
    users = np.unique(data["user"])
    np.random.default_rng(42).shuffle(users)
    test = np.isin(data["user"], users[::5])
    train = ~test
    base = base_features(data, train)
    p = logistic(data, base, train, test)
    y = data["target"][test]
    result = {"input": str(input_path), "seed": 42, "targets": len(data["target"]),
              "eligible_students": len(users), "test_targets": int(test.sum()),
              "test_students": len(users[::5]), "model": "logistic_base",
              "target_encoding": "five-fold by student in fit; full fit for test",
              "logloss": logloss(y, p), "brier": brier(y, p), "auc_midrank": auc(y, p)}
    Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])

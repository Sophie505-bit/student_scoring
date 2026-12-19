"""Fixed aggregate-event logistic control for EdNet RQ1."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ednet_heterogeneous_pilot import base_features, brier, auc, logloss


def fit_predict(x, y, train, test):
    x = x.astype(np.float32)
    mean = x[train, 10:].mean(0)
    std = x[train, 10:].std(0)
    x[:, 10:] = (x[:, 10:] - mean) / np.maximum(std, 0.1)
    x[:, 10:] = np.clip(x[:, 10:], -5, 5)
    features = torch.from_numpy(x)
    target = torch.from_numpy(y.astype(np.float32))
    model = nn.Linear(x.shape[1], 1)
    torch.manual_seed(100)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    train_ix = np.flatnonzero(train)
    def closure():
        opt.zero_grad()
        out = model(features[train_ix]).squeeze(1)
        objective = nn.functional.binary_cross_entropy_with_logits(out, target[train_ix])
        objective = objective + 0.0001 * model.weight.square().sum()
        objective.backward()
        return objective
    opt.step(closure)
    with torch.no_grad():
        return torch.sigmoid(model(features[np.flatnonzero(test)])).squeeze(1).numpy()


def run(input_path, output_root):
    torch.set_num_threads(2)
    data = np.load(input_path)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    records, scores = [], []
    for seed in (42, 43, 44):
        users = np.unique(data["user"])
        np.random.default_rng(seed).shuffle(users)
        test_users = set(users[::5])
        train = ~np.isin(data["user"], list(test_users))
        test = ~train
        base = base_features(data, train)
        # Mask padded positions. Sum records event volume; mean records type mix.
        length = data["mixed_len"].astype(np.float32)
        mixed_sum = data["mixed"].sum(1)
        mixed_mean = mixed_sum / np.maximum(length[:, None], 1)
        x = np.column_stack((base, np.log1p(length), mixed_sum, mixed_mean))
        p = fit_predict(x, data["target"], train, test)
        y = data["target"][test]
        scores.append({"seed": seed, "model": "logistic_event_aggregates", "test_targets": len(y),
                       "logloss": logloss(y, p), "brier": brier(y, p), "auc": auc(y, p)})
        for idx, prob in zip(np.flatnonzero(test), p):
            records.append({"seed": seed, "index": int(idx), "user_id": str(data["user"][idx]),
                            "target": int(data["target"][idx]), "probability": float(prob)})
        print(seed, scores[-1]["logloss"], flush=True)
    for name, rows in (("aggregate_predictions.csv", records), ("aggregate_metrics.csv", scores)):
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run(*sys.argv[1:3])


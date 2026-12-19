"""Paired EdNet RQ1 pilot with an event-stream ablation on fixed students.

Run: python ednet_heterogeneous_pilot.py inputs.npz output_directory
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


MAX_EPOCH = 10
BATCH = 512
HIDDEN = 20
STARTS = (0, 1)


def logloss(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, np.float64)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log1p(-p)))


def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def auc(y, p):
    y = np.asarray(y)
    n1, n0 = int(y.sum()), len(y) - int(y.sum())
    if not n1 or not n0:
        return None
    order = np.argsort(p)
    ranks = np.empty(len(y), np.float64)
    ranks[order] = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def base_features(data, train):
    y = data["target"].astype(np.float32)
    _, q = np.unique(data["question"], return_inverse=True)
    n = np.bincount(q[train], minlength=q.max() + 1)
    s = np.bincount(q[train], weights=y[train], minlength=q.max() + 1)
    global_sum, global_n = float(y[train].sum()), int(train.sum())
    own = train.astype(np.float32)
    prior = (s[q] - own * y + 20 * (global_sum - own * y) / (global_n - own)) / (n[q] - own + 20)
    count = data["prior_answers"].astype(np.float32)
    correct = data["prior_right"].astype(np.float32)
    part = data["part"].astype(int)
    return np.column_stack((prior, np.log1p(count) / 8, correct / np.maximum(count, 1),
                            np.eye(7, dtype=np.float32)[part - 1])).astype(np.float32)


class TwoStream(nn.Module):
    def __init__(self, base_dim, mixed_dim, item_count):
        super().__init__()
        self.submit_gru = nn.GRU(4, HIDDEN, batch_first=True)
        self.item_embedding = nn.Embedding(item_count + 1, 8, padding_idx=0)
        self.mixed_gru = nn.GRU(mixed_dim + 8, HIDDEN, batch_first=True)
        self.head = nn.Linear(base_dim + HIDDEN * 2, 1)

    def forward(self, submit, submit_len, mixed, mixed_item, mixed_len, base):
        sh, _ = self.submit_gru(submit)
        mh, _ = self.mixed_gru(torch.cat((mixed, self.item_embedding(mixed_item)), 2))
        i = torch.arange(len(submit), device=submit.device)
        s = sh[i, submit_len.long() - 1]
        m = mh[i, mixed_len.long() - 1]
        return self.head(torch.cat((base, s, m), 1)).squeeze(1)


def train_predict(data, base, train, evaluate, mode, epochs, init, curves=False):
    torch.manual_seed(init)
    y = torch.from_numpy(data["target"].astype(np.float32))
    s = torch.from_numpy(data["submit"])
    sl = torch.from_numpy(data["submit_len"].astype(np.int64))
    m = torch.from_numpy(data["mixed"] if mode in ("heterogeneous", "heterogeneous_no_item")
                         else np.zeros_like(data["mixed"]))
    item = data["mixed_item"].astype(np.int64).copy() if mode == "heterogeneous" else np.zeros_like(data["mixed_item"], dtype=np.int64)
    if mode == "heterogeneous":
        known = np.zeros(int(item.max()) + 1, dtype=bool)
        known[np.unique(item[train])] = True
        item[~known[item]] = 0  # test-only item IDs have no learned embedding
    mi = torch.from_numpy(item)
    ml = torch.from_numpy(data["mixed_len"].astype(np.int64))
    b = torch.from_numpy(base)
    model = TwoStream(b.shape[1], m.shape[2], int(data["mixed_item"].max()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    objective = nn.BCEWithLogitsLoss()
    train_ix = np.flatnonzero(train)
    eval_ix = np.flatnonzero(evaluate)
    result = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in np.array_split(np.random.default_rng(init + epoch).permutation(train_ix),
                                 max(1, int(np.ceil(len(train_ix) / BATCH)))):
            optimizer.zero_grad()
            loss = objective(model(s[ix], sl[ix], m[ix], mi[ix], ml[ix], b[ix]), y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if curves or epoch == epochs:
            model.eval()
            pred = []
            with torch.no_grad():
                for ix in np.array_split(eval_ix, max(1, int(np.ceil(len(eval_ix) / BATCH)))):
                    pred.extend(torch.sigmoid(model(s[ix], sl[ix], m[ix], mi[ix], ml[ix], b[ix])).numpy())
            pred = np.asarray(pred, np.float64)
            result.append((epoch, pred, logloss(data["target"][evaluate], pred)))
    return result


def logistic(data, base, train, test):
    torch.manual_seed(100)
    x = torch.from_numpy(base)
    y = torch.from_numpy(data["target"].astype(np.float32))
    model = nn.Linear(x.shape[1], 1)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    train_ix = np.flatnonzero(train)
    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[train_ix]).squeeze(1), y[train_ix])
        loss = loss + 0.0001 * model.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.sigmoid(model(x[np.flatnonzero(test)])).squeeze(1).numpy()


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(input_path, output_dir):
    torch.set_num_threads(2)
    data = np.load(input_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    users = np.unique(data["user"])
    np.random.default_rng(42).shuffle(users)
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
    validation, metrics, predictions = [], [], []
    for mode in ("submit_only", "heterogeneous"):
        curve = train_predict(data, base_inner, inner, val, mode, MAX_EPOCH, 4242, True)
        for epoch, _, loss in curve:
            validation.append({"model": mode, "epoch": epoch, "validation_logloss": loss})
        chosen = min(curve, key=lambda x: x[2])[0]
        print("selected", mode, chosen, "validation", min(x[2] for x in curve), flush=True)
        for start in STARTS:
            pred = train_predict(data, base_outer, outer, test, mode, chosen, 5000 + start)[-1][1]
            y = data["target"][test]
            metrics.append({"model": mode, "start": start, "selected_epoch": chosen,
                            "test_targets": len(y), "logloss": logloss(y, pred),
                            "brier": brier(y, pred), "auc": auc(y, pred)})
            for idx, p in zip(np.flatnonzero(test), pred):
                predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                                    "time_ms": int(data["time"][idx]), "question_id": str(data["question"][idx]),
                                    "target": int(data["target"][idx]), "model": mode,
                                    "start": start, "probability": float(p)})
            print("tested", mode, start, metrics[-1]["logloss"], flush=True)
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
    write_csv(output / "validation.csv", validation)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "predictions.csv", predictions)
    (output / "protocol.json").write_text(json.dumps({"seed": 42, "students": len(users),
        "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        "inner_train_students": len(users) - len(test_users) - len(val_users),
        "validation_students": len(val_users), "test_students": len(test_users),
        "inner_train_targets": int(inner.sum()), "validation_targets": int(val.sum()),
        "outer_train_targets": int(outer.sum()), "test_targets": int(test.sum()),
        "max_epoch": MAX_EPOCH, "batch": BATCH, "hidden": HIDDEN,
        "starts": STARTS, "target": "first response to question at first bundle entry",
        "timing": "strictly earlier than bundle entry"}, indent=2), encoding="utf-8")
    print("logistic", metrics[-1]["logloss"])


if __name__ == "__main__":
    run(*sys.argv[1:3])

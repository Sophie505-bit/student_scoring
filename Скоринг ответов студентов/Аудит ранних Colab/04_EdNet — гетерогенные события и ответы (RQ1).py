from pathlib import Path
if not Path('ednet_regions.zip').exists():
    from google.colab import files
    files.upload()
assert Path('ednet_regions.zip').exists()


import csv, io, zipfile
with zipfile.ZipFile('ednet_regions.zip') as archive:
    name = next(n for n in archive.namelist() if n.startswith('u') and n.endswith('.csv'))
    with archive.open(name) as file:
        sample = list(csv.DictReader(io.TextIOWrapper(file, encoding='utf-8-sig')))[:6]
print('Реальный файл:', name)
for row in sample:
    print(row)


"""Build leakage-safe EdNet KT4 targets and two aligned event histories.

Run: python ednet_heterogeneous_prepare.py ednet_regions.zip output.npz audit.json
"""

import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


ACTIONS = ("enter", "respond", "quit", "submit", "pause_audio", "play_audio",
           "erase_choice", "play_video", "pause_video", "undo_erase_choice",
           "pay", "refund", "enroll_coupon")
SOURCES = ("diagnosis", "sprint", "archive", "adaptive_offer", "my_note",
           "review", "review_quiz", "tutor", "", "other")
KIND = ("q", "b", "e", "l", "p", "other")
PLATFORM = ("mobile", "web", "other")
ANSWER = ("a", "b", "c", "d", "other")
WINDOW = 20


def one_hot(value, names):
    out = np.zeros(len(names), dtype=np.float32)
    out[names.index(value) if value in names else len(names) - 1] = 1
    return out


def event_features(row):
    action = row["action_type"]
    item = row["item_id"]
    cursor = row["cursor_time"]
    # No future event fields are used. A graded result is attached only at submit.
    return np.concatenate((
        one_hot(action, ACTIONS), one_hot(item[:1], KIND),
        one_hot(row["source"], SOURCES), one_hot(row["platform"], PLATFORM),
        one_hot(row["user_answer"], ANSWER),
        np.array([np.log1p(max(float(cursor or 0), 0)) / 15,
                  1.0 if cursor else 0.0], dtype=np.float32)
    )).astype(np.float32)


def window_before(history, start, width):
    return [entry for entry in history if entry[0] < start][-width:]


def padded(features, width, dimension):
    out = np.zeros((width, dimension), dtype=np.float32)
    if features:
        out[:len(features)] = np.asarray(features, dtype=np.float32)
    return out


def prepare(source, output, audit_path):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    audit = Counter()
    action_count = Counter()
    source_count = Counter()
    with zipfile.ZipFile(source) as archive:
        questions = {r["question_id"]: r for r in csv.DictReader(
            io.TextIOWrapper(archive.open("questions.csv"), encoding="utf-8-sig"))}
        for filename in sorted(n for n in archive.namelist() if n.startswith("u") and n.endswith(".csv")):
            user = filename[:-4]
            rows = list(csv.DictReader(io.TextIOWrapper(archive.open(filename), encoding="utf-8-sig")))
            rows.sort(key=lambda r: int(r["timestamp"]))  # stable on ties
            events, submits = [], []
            seen_bundles = set()
            active = None
            pending = {}
            snapshot = None
            for row in rows:
                t = int(row["timestamp"])
                action, item = row["action_type"], row["item_id"]
                action_count[action] += 1
                source_count[row["source"]] += 1
                graded = None
                if action == "enter" and item.startswith("b"):
                    active = item
                    fresh = item not in seen_bundles
                    seen_bundles.add(item)
                    pending = {}
                    if fresh:
                        old_events = window_before(events, t, WINDOW)
                        old_submits = window_before(submits, t, WINDOW)
                        n_prior_answers = sum(e[2] for e in submits if e[0] < t)
                        prior_right = sum(e[3] for e in submits if e[0] < t)
                        snapshot = (t, old_events, old_submits, n_prior_answers, prior_right)
                    else:
                        snapshot = None
                elif action == "respond" and active and item in questions and questions[item]["bundle_id"] == active:
                    pending[item] = row["user_answer"]
                elif action == "submit" and item == active:
                    marks = {q: int(a == questions[q]["correct_answer"])
                             for q, a in pending.items() if a in ("a", "b", "c", "d")}
                    graded = (len(marks), sum(marks.values()))
                    if snapshot is not None:
                        start, past_events, past_submits, count, right = snapshot
                        if count >= 20:
                            for q, y in marks.items():
                                # Same target attempts and same event cutoff for both variants.
                                records.append((user, start, q, int(questions[q]["part"]),
                                                y, count, right, past_events, past_submits))
                        else:
                            audit["excluded_under_20_prior_answers"] += len(marks)
                        audit["first_bundle_question_targets"] += len(marks)
                    submits.append((t, item, graded[0], graded[1]))
                    active, snapshot = None, None
                if action != "submit":
                    events.append((t, event_features(row), item))
            audit["users_scanned"] += 1
    # A target is defined at bundle entry; simultaneous preceding events are already excluded.
    # Multiple questions in the bundle legitimately share the same timestamp and history.
    dim = len(event_features({"action_type": "enter", "item_id": "b1", "source": "",
                              "platform": "", "user_answer": "", "cursor_time": ""}))
    n = len(records)
    mixed = np.zeros((n, WINDOW, dim), np.float32)
    mixed_item = np.zeros((n, WINDOW), np.int32)
    submit = np.zeros((n, WINDOW, 4), np.float32)
    mixed_len = np.zeros(n, np.int16)
    submit_len = np.zeros(n, np.int16)
    user, time, question, part, target, count, right = [], [], [], [], [], [], []
    item_vocab = {item: i + 1 for i, item in enumerate(sorted({e[2] for record in records for e in record[7]}))}
    for i, (u, t, q, p, y, c, r, events, sends) in enumerate(records):
        mixed[i] = padded([x[1] for x in events], WINDOW, dim)
        mixed_item[i, :len(events)] = [item_vocab[e[2]] for e in events]
        mixed_len[i] = len(events)
        simple = []
        for st, item, num, good in sends:
            simple.append([good / max(num, 1), np.log1p(num) / 5,
                           np.log1p((t - st) / 1000) / 20, 1.0])
        submit[i] = padded(simple, WINDOW, 4)
        submit_len[i] = len(sends)
        user.append(u);time.append(t);question.append(q);part.append(p)
        target.append(y);count.append(c);right.append(r)
    np.savez_compressed(output, mixed=mixed, mixed_item=mixed_item, submit=submit, mixed_len=mixed_len,
                        submit_len=submit_len, user=np.asarray(user), time=np.asarray(time),
                        question=np.asarray(question), part=np.asarray(part, np.int8),
                        target=np.asarray(target, np.int8), prior_answers=np.asarray(count),
                        prior_right=np.asarray(right))
    audit = {**audit, "eligible_targets": n, "eligible_users": len(set(user)),
             "mixed_feature_dimension": dim, "item_vocab_size": len(item_vocab), "window": WINDOW,
             "rule": "target at first bundle enter; only events with timestamp < enter; >=20 prior graded answers"}
    Path(audit_path).write_text(json.dumps({**audit, "actions": action_count,
                                            "sources": source_count}, ensure_ascii=False,
                                           indent=2), encoding="utf-8")
    print(json.dumps({"eligible_targets": n, "eligible_users": len(set(user)),
                      "mixed_dimension": dim, "actions": action_count}, ensure_ascii=False))



prepare('ednet_regions.zip', 'ednet_heterogeneous_inputs.npz', 'audit.json')
print(Path('audit.json').read_text(encoding='utf-8')[:3000])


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
    m = torch.from_numpy(data["mixed"] if mode == "heterogeneous" else np.zeros_like(data["mixed"]))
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



run('ednet_heterogeneous_inputs.npz', 'ednet_rq1_results')


"""Check paired RQ1 predictions and estimate a student-cluster interval."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def loss(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, np.float64)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def audit(folder):
    folder = Path(folder)
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    grouped = defaultdict(dict)
    for row in rows:
        key = int(row["index"])
        model = row["model"] + "_" + row["start"]
        assert model not in grouped[key]
        grouped[key][model] = row
    keys = sorted(grouped)
    assert all(len(grouped[k]) == 5 for k in keys)
    assert all(len({grouped[k][m]["target"] for m in grouped[k]}) == 1 for k in keys)
    assert all(len({grouped[k][m]["user_id"] for m in grouped[k]}) == 1 for k in keys)
    y = np.asarray([int(grouped[k]["logistic_base_0"]["target"]) for k in keys])
    users = np.asarray([grouped[k]["logistic_base_0"]["user_id"] for k in keys])
    model_p = {}
    for mode in ("submit_only", "heterogeneous"):
        model_p[mode] = np.mean([[float(grouped[k][f"{mode}_{start}"]["probability"])
                                  for k in keys] for start in (0, 1)], axis=0)
    model_p["logistic_base"] = np.asarray([float(grouped[k]["logistic_base_0"]["probability"])
                                            for k in keys])
    metric = {name: float(loss(y, p).mean()) for name, p in model_p.items()}
    delta = loss(y, model_p["heterogeneous"]) - loss(y, model_p["submit_only"])
    unique, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=delta, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    rng = np.random.default_rng(20261215)
    sample = rng.integers(len(unique), size=(5000, len(unique)))
    estimates = sums[sample].sum(1) / counts[sample].sum(1)
    result = {"test_targets": len(keys), "test_students": len(unique),
              "logloss": metric, "heterogeneous_minus_submit_only": float(delta.mean()),
              "student_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
              "better_for_heterogeneous": bool(delta.mean() < 0)}
    (folder / "paired_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))



audit('ednet_rq1_results')


import zipfile
with zipfile.ZipFile('ednet_rq1_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ['audit.json', 'ednet_rq1_results/protocol.json',
                 'ednet_rq1_results/validation.csv', 'ednet_rq1_results/metrics.csv',
                 'ednet_rq1_results/predictions.csv', 'ednet_rq1_results/paired_audit.json']:
        archive.write(name)
from google.colab import files
files.download('ednet_rq1_results.zip')

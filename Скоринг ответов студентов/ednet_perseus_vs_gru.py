"""EdNet pilot: pinned Perseus BERT history aggregator vs a matched GRU.

Uses the same unified event encoders, target context, students and tuning budget.
This exercises the official history aggregator, not the full Perseus YAML pipeline.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ednet_heterogeneous_pilot import base_features, brier, auc, logloss
from perseus_pinned.bert import Aggregator as PerseusBert


DIM = 32
BATCH = 512
MAX_EPOCH = 30
STARTS = (0, 1)
LR = 0.002


class SequenceScorer(nn.Module):
    def __init__(self, backbone, base_dim, submit_dim, other_dim):
        super().__init__()
        self.backbone_name = backbone
        self.submit_encoder = nn.Linear(submit_dim, DIM)
        self.other_encoder = nn.Linear(other_dim, DIM)
        self.event_type = nn.Embedding(3, DIM, padding_idx=0)
        self.context_encoder = nn.Linear(base_dim, DIM)
        if backbone == "perseus_bert":
            self.backbone = PerseusBert(DIM, 41, num_heads=1, num_layers=1, dropout=0.1)
        elif backbone == "gru":
            self.backbone = nn.GRU(DIM, DIM, batch_first=True)
        else:
            raise ValueError(backbone)
        self.head = nn.Linear(DIM, 1)

    def forward(self, kind, submit, other, length, base):
        batch = len(kind)
        events = torch.where(kind.unsqueeze(-1) == 1,
                             self.submit_encoder(submit),
                             self.other_encoder(other))
        events = (events + self.event_type(kind)) * (kind != 0).unsqueeze(-1)
        sequence = torch.zeros((batch, 41, DIM), device=events.device, dtype=events.dtype)
        sequence[:, :40] = events
        rows = torch.arange(batch, device=events.device)
        sequence[rows, length.long()] = self.context_encoder(base)
        if self.backbone_name == "perseus_bert":
            valid = torch.arange(41, device=events.device)[None, :] <= length[:, None]
            positions = valid.long().cumsum(1) * valid.long()
            mask = (~valid[:, None, :]).expand(-1, 41, -1)
            encoded = self.backbone(sequence, positions, positions, mask)
        else:
            encoded, _ = self.backbone(sequence)
        return self.head(encoded[rows, length.long()]).squeeze(-1)


def fit(data, base, train, evaluate, backbone, epochs, init, curve=False):
    torch.manual_seed(init)
    kind = torch.from_numpy(data["kind"].astype(np.int64))
    submit = torch.from_numpy(data["submit"])
    other = torch.from_numpy(data["other"])
    length = torch.from_numpy(data["length"].astype(np.int64))
    context = torch.from_numpy(base)
    target = torch.from_numpy(data["target"].astype(np.float32))
    model = SequenceScorer(backbone, context.shape[1], submit.shape[2], other.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0001)
    objective = nn.BCEWithLogitsLoss()
    train_idx = np.flatnonzero(train)
    eval_idx = np.flatnonzero(evaluate)
    results = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(init + epoch).permutation(train_idx)
        for ix in np.array_split(order, max(1, int(np.ceil(len(order) / BATCH)))):
            optimizer.zero_grad()
            logits = model(kind[ix], submit[ix], other[ix], length[ix], context[ix])
            loss = objective(logits, target[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if curve or epoch == epochs:
            model.eval()
            predicted = []
            with torch.no_grad():
                for ix in np.array_split(eval_idx, max(1, int(np.ceil(len(eval_idx) / BATCH)))):
                    predicted.extend(torch.sigmoid(model(kind[ix], submit[ix], other[ix],
                                                          length[ix], context[ix])).numpy())
            p = np.asarray(predicted, np.float64)
            results.append((epoch, p, logloss(data["target"][evaluate], p)))
        print(backbone, "epoch", epoch, "validation" if curve else "train",
              results[-1][2] if (curve or epoch == epochs) else "", flush=True)
    return results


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
    if not (inner.any() and val.any() and test.any()):
        raise ValueError("student split produced an empty partition")
    if len(set(data["user"][test]) & set(data["user"][outer])):
        raise ValueError("a test student also appears in training")
    base_inner = base_features(data, inner)
    base_outer = base_features(data, outer)
    validation, metrics, predictions = [], [], []
    for backbone in ("gru", "perseus_bert"):
        curve = fit(data, base_inner, inner, val, backbone, MAX_EPOCH, 4242, curve=True)
        for epoch, _, value in curve:
            validation.append({"model": backbone, "epoch": epoch, "validation_logloss": value})
        chosen = min(curve, key=lambda x: x[2])[0]
        print("selected", backbone, chosen, flush=True)
        for start in STARTS:
            p = fit(data, base_outer, outer, test, backbone, chosen, 5000 + start)[-1][1]
            y = data["target"][test]
            metrics.append({"model": backbone, "start": start, "selected_epoch": chosen,
                            "test_targets": len(y), "logloss": logloss(y, p),
                            "brier": brier(y, p), "auc": auc(y, p)})
            for idx, prob in zip(np.flatnonzero(test), p):
                predictions.append({"index": int(idx), "user_id": str(data["user"][idx]),
                                    "time_ms": int(data["target_time"][idx]),
                                    "question_id": str(data["question"][idx]),
                                    "target": int(data["target"][idx]), "model": backbone,
                                    "start": start, "probability": float(prob)})
            print("tested", backbone, start, metrics[-1]["logloss"], flush=True)
    write_csv(output / "validation.csv", validation)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "predictions.csv", predictions)
    protocol = {"seed": 42, "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
                "target_count": len(data["target"]), "test_targets": int(test.sum()),
                "test_students": len(test_users), "validation_students": len(val_users),
                "backbones": ["torch_gru", "perseus_history_bert_at_abcb36873ea791fa7e15c63cb8ac3036ed7fb401"],
                "same_event_encoders": True, "sequence_max_events": 40,
                "same_history_and_target_context": True, "selected_epoch_by_validation": True,
                "max_epoch": MAX_EPOCH, "batch": BATCH, "dim": DIM,
                "learning_rate": LR, "starts": STARTS,
                "full_perseus_pipeline": False}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run(*sys.argv[1:3])


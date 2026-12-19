"""Train paired GRU baselines on fixed MoocRadar RQ2 inputs (requires PyTorch)."""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEEDS = (42, 43, 44, 45, 46)
EPOCHS = 8
BATCH_SIZE = 256
HIDDEN_SIZE = 32
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001


class HistoryGRU(nn.Module):
    def __init__(self, base_features):
        super().__init__()
        self.gru = nn.GRU(input_size=4, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE + base_features, 1)

    def forward(self, sequence, lengths, base):
        hidden_by_step, _ = self.gru(sequence)
        last = hidden_by_step[torch.arange(sequence.shape[0], device=sequence.device), lengths.long() - 1]
        return self.head(torch.cat((last, base), dim=1)).squeeze(1)


def auc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return None
    order = np.argsort(p)
    sorted_p, sorted_y = p[order], y[order]
    rank_sum = 0.0
    i = 0
    while i < len(y):
        j = i + 1
        while j < len(y) and sorted_p[j] == sorted_p[i]:
            j += 1
        rank_sum += sorted_y[i:j].sum() * (i + 1 + j) / 2
        i = j
    return float((rank_sum - n1 * (n1 + 1) / 2) / (n0 * n1))


def metrics(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"logloss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            "brier": float(np.mean((y - p) ** 2)), "auc": auc(y, p)}


def train_once(data, seed, variant, device):
    torch.manual_seed(seed + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 1000)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    base = torch.from_numpy(data[f"base_{variant}_{seed}"].astype(np.float32)).to(device)
    sequence = torch.from_numpy(data[f"seq_{variant}"].astype(np.float32)).to(device)
    lengths = torch.from_numpy(data[f"len_{variant}"].astype(np.int64)).to(device)
    target = torch.from_numpy(data["target"].astype(np.float32)).to(device)
    train_mask = data[f"train_{seed}"].astype(bool)
    train_idx = torch.from_numpy(np.flatnonzero(train_mask)).to(device)
    test_idx = np.flatnonzero(~train_mask)
    model = HistoryGRU(base.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    objective = nn.BCEWithLogitsLoss()
    curve = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffled = train_idx[torch.randperm(len(train_idx), device=device)]
        sum_loss = 0.0
        for batch in shuffled.split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(sequence[batch], lengths[batch], base[batch])
            loss = objective(logits, target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sum_loss += float(loss.item()) * len(batch)
        curve.append({"seed": seed, "model": f"gru_{variant}", "epoch": epoch,
                      "train_logloss": sum_loss / len(train_idx)})
    model.eval()
    test_tensor = torch.from_numpy(test_idx).to(device)
    outputs = []
    with torch.no_grad():
        for batch in test_tensor.split(1024):
            outputs.append(torch.sigmoid(model(sequence[batch], lengths[batch], base[batch])).cpu().numpy())
    p = np.concatenate(outputs)
    y = data["target"][test_idx]
    return test_idx, p, metrics(y, p), curve


def run(input_path, baseline_metrics_path, output_dir):
    input_path, baseline_metrics_path, output_dir = Path(input_path), Path(baseline_metrics_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest().upper()
    data = np.load(input_path, allow_pickle=False)
    assert len(data["target"]) == 17656
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "input_sha256:", source_sha256, flush=True)
    metric_rows, prediction_rows, curves = [], [], []
    for seed in SEEDS:
        for variant in ("same", "all"):
            idx, p, score, curve = train_once(data, seed, variant, device)
            metric_rows.append({"seed": seed, "model": f"gru_{variant}", "test_targets": len(idx), **score})
            curves.extend(curve)
            for row_i, probability in zip(idx, p):
                prediction_rows.append({"seed": seed, "model": f"gru_{variant}",
                                        "user_id": str(data["user_id"][row_i]),
                                        "time": str(data["time"][row_i]),
                                        "problem_id": str(data["problem_id"][row_i]),
                                        "course_id": str(data["course_id"][row_i]),
                                        "target": int(data["target"][row_i]), "probability": float(probability)})
            print(seed, variant, score, flush=True)
    baseline = list(csv.DictReader(baseline_metrics_path.open(encoding="utf-8")))
    baseline = [r for r in baseline if r["model"] in ("summary_same", "summary_all", "ordered_same", "ordered_all")]
    summary = []
    for seed in SEEDS:
        current = {r["model"]: float(r["logloss"]) for r in metric_rows if r["seed"] == seed}
        current.update({r["model"]: float(r["logloss"]) for r in baseline if int(r["seed"]) == seed})
        summary.append({"seed": seed, **current,
                        "gru_all_minus_gru_same": current["gru_all"] - current["gru_same"],
                        "gru_all_minus_summary_all": current["gru_all"] - current["summary_all"]})
    for filename, rows in (("gru_metrics.csv", metric_rows), ("gru_predictions.csv", prediction_rows),
                           ("gru_training_curve.csv", curves), ("gru_comparison.csv", summary)):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    protocol = {"input_sha256": source_sha256, "seeds": SEEDS, "epochs": EPOCHS,
                "batch_size": BATCH_SIZE, "hidden_size": HIDDEN_SIZE, "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY, "device": str(device),
                "selection": "Same 17,656 targets and user splits as five-split summary baselines",
                "model": "One-layer GRU. Sequence has last 20 prior answers, oldest first; input [correct, log1p(days since event), same-course flag, real-event mask]. Its final state is concatenated with the same base summary features before one linear sigmoid head.",
                "training": "8 fixed epochs, no test-guided tuning; same optimizer and budget for both variants.",
                "limitations": "Single network initialization per split/variant; fixed hyperparameters. GRU receives task prior and summaries, so this is an order-aware extension of the summary baseline, not a pure DKT replication.",
                "paired_logloss": summary}
    (output_dir / "gru_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(output_dir / "moocradar_gru_results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.glob("gru_*.*"):
            if path.name != "moocradar_gru_results.zip":
                archive.write(path, path.name)
    print(json.dumps({"paired_logloss": summary}, ensure_ascii=False, indent=2), flush=True)
    return protocol


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(*sys.argv[1:])

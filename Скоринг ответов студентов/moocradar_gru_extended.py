"""Extended epoch and batch search for GRU on fixed MoocRadar splits.

Usage: python moocradar_gru_extended.py INPUT.npz stability_metrics.csv OUTPUT_DIR
"""

import csv
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn


OUTER_SEEDS = (42, 43, 44, 45, 46)
VARIANTS = ("same", "all")
LEARNING_RATES = (0.003,)
BATCH_OPTIONS = (256, 1024)
FINAL_STARTS = (0, 1, 2)
MAX_VALIDATION_EPOCHS = 24
HIDDEN = 32
WEIGHT_DECAY = 0.0001


class HistoryGRU(nn.Module):
    def __init__(self, base_features):
        super().__init__()
        self.gru = nn.GRU(4, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN + base_features, 1)

    def forward(self, sequence, lengths, base):
        steps, _ = self.gru(sequence)
        last = steps[torch.arange(len(lengths), device=lengths.device), lengths.long() - 1]
        return self.head(torch.cat((last, base), dim=1)).squeeze(1)


def score(y, p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    y = y.astype(np.float64)
    n1, n0 = int(y.sum()), len(y) - int(y.sum())
    auc = None
    if n1 and n0:
        order = np.argsort(p)
        pp, yy = p[order], y[order]
        rank_sum, i = 0.0, 0
        while i < len(yy):
            j = i + 1
            while j < len(yy) and pp[j] == pp[i]:
                j += 1
            rank_sum += yy[i:j].sum() * (i + 1 + j) / 2
            i = j
        auc = float((rank_sum - n1 * (n1 + 1) / 2) / (n0 * n1))
    return {"logloss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            "brier": float(np.mean((y - p) ** 2)), "auc": auc}


def split_inner(data, outer_seed):
    outer_train = data[f"train_{outer_seed}"].astype(bool)
    users = np.unique(data["user_id"][outer_train])
    rng = np.random.default_rng(outer_seed + 2027)
    rng.shuffle(users)
    val_users = users[::5]
    val = outer_train & np.isin(data["user_id"], val_users)
    inner_train = outer_train & ~val
    assert inner_train.any() and val.any()
    assert not np.intersect1d(data["user_id"][inner_train], data["user_id"][val]).size
    assert not np.intersect1d(data["user_id"][outer_train], data["user_id"][~outer_train]).size
    return inner_train, val


def task_prior_from_inner(data, inner_train, alpha=20.0):
    """For training rows use leave-one-out; validation labels never enter prior."""
    target = data["target"].astype(np.float64)
    _, problem_index = np.unique(data["problem_id"], return_inverse=True)
    counts = np.bincount(problem_index[inner_train], minlength=problem_index.max() + 1)
    sums = np.bincount(problem_index[inner_train], weights=target[inner_train],
                       minlength=problem_index.max() + 1)
    own = inner_train.astype(np.float64)
    total = int(inner_train.sum())
    correct = float(target[inner_train].sum())
    assert total > 1
    background = np.where(inner_train, (correct - target) / (total - 1), correct / total)
    return (sums[problem_index] - own * target + alpha * background) / (counts[problem_index] - own + alpha)


def validation_base(data, seed, variant, inner_train):
    base = data[f"base_{variant}_{seed}"].astype(np.float32).copy()
    base[:, 1] = task_prior_from_inner(data, inner_train)
    # The other numeric columns were standardized on outer training users.
    # A second affine standardization on inner training users removes any use
    # of validation covariate statistics during model selection.
    numeric_end = 6 if variant == "same" else 11
    for column in range(1, numeric_end):
        mean = float(base[inner_train, column].mean())
        std = float(base[inner_train, column].std())
        base[:, column] = (base[:, column] - mean) / max(std, 1e-8)
    return base


def fit(data, base_array, variant, train_mask, eval_mask, lr, epochs, init_seed,
        device, batch_size, record_each_epoch=False):
    torch.manual_seed(init_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(init_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    sequence = torch.from_numpy(data[f"seq_{variant}"].astype(np.float32)).to(device)
    lengths = torch.from_numpy(data[f"len_{variant}"].astype(np.int64)).to(device)
    base = torch.from_numpy(base_array.astype(np.float32)).to(device)
    target = torch.from_numpy(data["target"].astype(np.float32)).to(device)
    train_idx = torch.from_numpy(np.flatnonzero(train_mask)).to(device)
    eval_idx = torch.from_numpy(np.flatnonzero(eval_mask)).to(device)
    model = HistoryGRU(base.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    objective = nn.BCEWithLogitsLoss()
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = train_idx[torch.randperm(len(train_idx), device=device)]
        for batch in shuffled.split(batch_size):
            optimizer.zero_grad()
            loss = objective(model(sequence[batch], lengths[batch], base[batch]), target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if record_each_epoch or epoch == epochs:
            model.eval()
            with torch.no_grad():
                predicted = []
                for batch in eval_idx.split(1024):
                    predicted.append(torch.sigmoid(model(sequence[batch], lengths[batch], base[batch])).cpu().numpy())
            p = np.concatenate(predicted)
            curve.append({"epoch": epoch, **score(data["target"][eval_mask], p)})
    return p, curve


def write_rows(path, rows, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(input_path, baseline_path, output_dir):
    input_path, baseline_path, output_dir = Path(input_path), Path(baseline_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(input_path, allow_pickle=False)
    assert len(data["target"]) == 17656
    assert hashlib.sha256(input_path.read_bytes()).hexdigest().upper() == "9FA193F92A24665EC19AA57B9FDE18BE546426043153ABEC7B4FB54F15EA3138"
    if not torch.cuda.is_available():
        torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = {(int(r["seed"]), r["model"]): float(r["logloss"])
                for r in csv.DictReader(baseline_path.open(encoding="utf-8"))}
    selection_rows, validation_rows, metric_rows, prediction_rows = [], [], [], []
    for seed in OUTER_SEEDS:
        inner_train, val = split_inner(data, seed)
        outer_train = data[f"train_{seed}"].astype(bool)
        test = ~outer_train
        for variant in VARIANTS:
            val_base = validation_base(data, seed, variant, inner_train)
            candidates = []
            for lr in LEARNING_RATES:
                for batch_size in BATCH_OPTIONS:
                    _, curve = fit(data, val_base, variant, inner_train, val, lr,
                                   MAX_VALIDATION_EPOCHS, seed + 5000, device, batch_size, True)
                    for row in curve:
                        validation_rows.append({"seed": seed, "variant": variant, "learning_rate": lr,
                                                "batch_size": batch_size,
                                                "train_targets": int(inner_train.sum()), "validation_targets": int(val.sum()),
                                                **row})
                    best = min(curve, key=lambda r: r["logloss"])
                    candidates.append({"learning_rate": lr, "batch_size": batch_size, **best})
            chosen = min(candidates, key=lambda r: r["logloss"])
            epochs = max(2, chosen["epoch"])
            selection_rows.append({"seed": seed, "variant": variant,
                                   "inner_train_users": int(np.unique(data["user_id"][inner_train]).size),
                                   "validation_users": int(np.unique(data["user_id"][val]).size),
                                   "test_users": int(np.unique(data["user_id"][test]).size),
                                   "learning_rate": chosen["learning_rate"], "batch_size": chosen["batch_size"], "epochs": epochs,
                                   "validation_logloss": chosen["logloss"]})
            outer_base = data[f"base_{variant}_{seed}"].astype(np.float32)
            test_idx = np.flatnonzero(test)
            starts = []
            for start in FINAL_STARTS:
                p, _ = fit(data, outer_base, variant, outer_train, test,
                           chosen["learning_rate"], epochs, seed + 10000 + start, device,
                           chosen["batch_size"])
                starts.append(p)
                model_name = f"gru_{variant}_start{start}"
                metric_rows.append({"seed": seed, "model": model_name, "test_targets": len(test_idx), **score(data["target"][test], p)})
                for i, probability in zip(test_idx, p):
                    prediction_rows.append({"seed": seed, "model": model_name,
                                            "user_id": str(data["user_id"][i]), "time": str(data["time"][i]),
                                            "problem_id": str(data["problem_id"][i]), "course_id": str(data["course_id"][i]),
                                            "target": int(data["target"][i]), "probability": float(probability)})
            ensemble = np.mean(np.stack(starts), axis=0)
            model_name = f"gru_{variant}_ensemble"
            metric_rows.append({"seed": seed, "model": model_name, "test_targets": len(test_idx), **score(data["target"][test], ensemble)})
            for i, probability in zip(test_idx, ensemble):
                prediction_rows.append({"seed": seed, "model": model_name,
                                        "user_id": str(data["user_id"][i]), "time": str(data["time"][i]),
                                        "problem_id": str(data["problem_id"][i]), "course_id": str(data["course_id"][i]),
                                        "target": int(data["target"][i]), "probability": float(probability)})
            print(seed, variant, "selected", chosen, "test", metric_rows[-1], flush=True)
    write_rows(output_dir / "selection.csv", selection_rows)
    write_rows(output_dir / "validation_curve.csv", validation_rows)
    write_rows(output_dir / "metrics.csv", metric_rows)
    write_rows(output_dir / "predictions.csv.gz", prediction_rows, True)
    comparison = []
    for seed in OUTER_SEEDS:
        same = next(r for r in metric_rows if r["seed"] == seed and r["model"] == "gru_same_ensemble")
        all_ = next(r for r in metric_rows if r["seed"] == seed and r["model"] == "gru_all_ensemble")
        comparison.append({"seed": seed, "test_targets": same["test_targets"],
                           "summary_same": baseline[(seed, "summary_same")],
                           "summary_all": baseline[(seed, "summary_all")],
                           "gru_same_ensemble": same["logloss"], "gru_all_ensemble": all_["logloss"],
                           "all_minus_same": all_["logloss"] - same["logloss"],
                           "gru_all_minus_summary_all": all_["logloss"] - baseline[(seed, "summary_all")]})
    write_rows(output_dir / "comparison.csv", comparison)
    protocol = {"input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest().upper(),
                "outer_seeds": OUTER_SEEDS, "variants": VARIANTS, "learning_rates": LEARNING_RATES,
                "batch_options": BATCH_OPTIONS,
                "final_starts": FINAL_STARTS, "max_validation_epochs": MAX_VALIDATION_EPOCHS,
                "hidden": HIDDEN, "weight_decay": WEIGHT_DECAY, "device": str(device),
                "selection": "Within each outer training set, 20% of users are held out for validation. Task prior is recomputed from inner training users and is leave-one-out on inner training rows. Select batch size and epoch on validation logloss at fixed learning rate 0.003. Retrain on all outer training users with three new initializations. Average their probabilities; evaluate once on unchanged outer test users.",
                "caveat": "This is a small prespecified search over batch size and epoch only. Seeds' test users overlap. Course-only response events do not test event-type heterogeneity."}
    (output_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_path = output_dir / "moocradar_gru_extended_results.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path != archive_path and path.is_file():
                archive.write(path, path.name)
    print("ARCHIVE", archive_path, archive_path.stat().st_size, flush=True)
    return comparison


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(*sys.argv[1:])

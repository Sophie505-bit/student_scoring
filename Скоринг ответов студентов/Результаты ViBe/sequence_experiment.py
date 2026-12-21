"""Matched ViBe GRU versus pinned Perseus history module; pilot or full protocol."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from ednet_protocol import auc_midrank
from perseus_pinned.bert import Aggregator as PerseusBert

DIM = 32
WINDOW = 40
BATCH = 512


class Scorer(nn.Module):
    def __init__(self, backbone, item_count, question_count, course_count):
        super().__init__()
        self.backbone_name = backbone
        self.answer_item = nn.Embedding(item_count + 1, 12, padding_idx=0)
        self.video_item = nn.Embedding(item_count + 1, 12, padding_idx=0)
        self.question = nn.Embedding(question_count + 1, 12, padding_idx=0)
        self.course = nn.Embedding(course_count + 1, 4, padding_idx=0)
        self.answer_encoder = nn.Linear(12 + 6, DIM)
        self.video_encoder = nn.Linear(12 + 6, DIM)
        self.event_type = nn.Embedding(3, DIM, padding_idx=0)
        self.context_encoder = nn.Linear(12 + 4 + 2, DIM)
        if backbone == "gru":
            self.backbone = nn.GRU(DIM, DIM, batch_first=True)
        elif backbone == "perseus_bert":
            self.backbone = PerseusBert(DIM, WINDOW + 1, num_heads=1,
                                       num_layers=1, dropout=.1)
        else:
            raise ValueError(backbone)
        self.head = nn.Linear(DIM, 1)

    def forward(self, kind, item, values, length, question, course, context):
        b = len(kind)
        item_embedding = torch.where(kind.unsqueeze(-1) == 1,
                                     self.answer_item(item), self.video_item(item))
        tokens = torch.cat((item_embedding, values), dim=-1)
        events = torch.where(kind.unsqueeze(-1) == 1,
                             self.answer_encoder(tokens), self.video_encoder(tokens))
        events = (events + self.event_type(kind)) * (kind != 0).unsqueeze(-1)
        sequence = torch.zeros((b, WINDOW + 1, DIM), device=kind.device)
        sequence[:, :WINDOW] = events
        rows = torch.arange(b, device=kind.device)
        target_context = torch.cat((self.question(question), self.course(course), context), dim=-1)
        sequence[rows, length.long()] = self.context_encoder(target_context)
        if self.backbone_name == "gru":
            encoded, _ = self.backbone(sequence)
        else:
            valid = torch.arange(WINDOW + 1, device=kind.device)[None, :] <= length[:, None]
            positions = valid.long().cumsum(1) * valid.long()
            mask = (~valid[:, None, :]).expand(-1, WINDOW + 1, -1)
            encoded = self.backbone(sequence, positions, positions, mask)
        return self.head(encoded[rows, length.long()]).squeeze(-1)


def metrics(y, p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, np.float64)
    return {"logloss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "auc": auc_midrank(y, p)}


def run(args):
    torch.set_num_threads(2)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    with open(args.input, "rb") as source:
        input_digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = np.load(args.input)
    arrays = {name: data[name] for name in data.files}
    all_users = np.unique(arrays["user"])
    rng = np.random.default_rng(42)
    rng.shuffle(all_users)
    if args.pilot_users:
        chosen = all_users[:args.pilot_users]
        keep = np.isin(arrays["user"], chosen)
        arrays = {name: value[keep] for name, value in arrays.items()}
        all_users = chosen
    train_users = all_users[:int(.6 * len(all_users))]
    valid_users = all_users[int(.6 * len(all_users)):int(.8 * len(all_users))]
    test_users = all_users[int(.8 * len(all_users)):]
    split = {"train": np.flatnonzero(np.isin(arrays["user"], train_users)),
             "valid": np.flatnonzero(np.isin(arrays["user"], valid_users)),
             "test": np.flatnonzero(np.isin(arrays["user"], test_users))}
    assert all(len(x) > 0 for x in split.values())
    assert not (set(train_users) & set(test_users) or set(valid_users) & set(test_users))
    print("split", {key: len(value) for key, value in split.items()}, flush=True)
    seen_question = np.unique(arrays["question"][split["train"]])
    seen_course = np.unique(arrays["course"][split["train"]])
    train_answer_kind = arrays["kind_answer"][split["train"]]
    seen_answer_item = np.unique(arrays["item_answer"][split["train"]][train_answer_kind == 1])
    train_mixed_kind = arrays["kind_mixed"][split["train"]]
    seen_video_item = np.unique(arrays["item_mixed"][split["train"]][train_mixed_kind == 2])
    question_known = np.isin(arrays["question"], seen_question)
    course_known = np.isin(arrays["course"], seen_course)
    answer_item_known = np.isin(arrays["item_answer"], seen_answer_item)
    mixed_answer_known = np.isin(arrays["item_mixed"], seen_answer_item)
    mixed_video_known = np.isin(arrays["item_mixed"], seen_video_item)
    answer_items = np.where(answer_item_known, arrays["item_answer"], 0)
    mixed_items = np.where((arrays["kind_mixed"] == 1) & mixed_answer_known |
                           (arrays["kind_mixed"] == 2) & mixed_video_known,
                           arrays["item_mixed"], 0)
    oov = {key: {"target_question": float((~question_known[ix]).mean()),
                 "target_course": float((~course_known[ix]).mean())}
           for key, ix in split.items()}
    print("unseen target categories mapped to zero", oov, flush=True)
    device = "cpu"
    target = torch.from_numpy(arrays["target"].astype(np.float32))
    question = torch.from_numpy(np.where(question_known, arrays["question"], 0).astype(np.int64))
    course = torch.from_numpy(np.where(course_known, arrays["course"], 0).astype(np.int64))
    context = torch.from_numpy(np.column_stack((np.log1p(arrays["prior_answers"]),
        (arrays["prior_correct"] + 1) / (arrays["prior_answers"] + 2))).astype(np.float32))
    payloads = {}
    for mode in ("answer", "mixed"):
        payloads[mode] = (torch.from_numpy(arrays[f"kind_{mode}"].astype(np.int64)),
                          torch.from_numpy((answer_items if mode == "answer" else mixed_items).astype(np.int64)),
                          torch.from_numpy(arrays[f"values_{mode}"].astype(np.float32)),
                          torch.from_numpy(arrays[f"length_{mode}"].astype(np.int64)))
    item_count = max(int(arrays["item_answer"].max()), int(arrays["item_mixed"].max()))
    q_count = int(arrays["question"].max())
    c_count = int(arrays["course"].max())
    objective = nn.BCEWithLogitsLoss()

    def evaluate(model, mode, indices):
        model.eval()
        out = []
        with torch.no_grad():
            for ix in np.array_split(indices, max(1, math.ceil(len(indices) / BATCH))):
                k, it, v, length = payloads[mode]
                out.extend(torch.sigmoid(model(k[ix], it[ix], v[ix], length[ix],
                                               question[ix], course[ix], context[ix])).numpy())
        return np.asarray(out, np.float32)

    def train(model, mode, learning_rate, seed, max_epochs, train_idx, valid_idx):
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        best_epoch, best_loss, best_state = 0, float("inf"), None
        curve = []
        checkpoint = checkpoint_dir / f"{mode}_{model.backbone_name}_{learning_rate}_seed{seed}.pt"
        signature = (input_digest, args.pilot_users, max_epochs, args.patience,
                     mode, model.backbone_name, learning_rate, seed)
        first_epoch = 1
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert tuple(saved["signature"]) == signature, checkpoint
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            best_epoch, best_loss = saved["best_epoch"], saved["best_loss"]
            best_state, curve = saved["best_state"], saved["curve"]
            first_epoch = saved["epoch"] + 1
            print("resumed", checkpoint.name, "after epoch", saved["epoch"], flush=True)
            if saved["complete"]:
                model.load_state_dict(best_state)
                return best_epoch, best_loss, curve
        for epoch in range(first_epoch, max_epochs + 1):
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(train_idx)
            for ix in np.array_split(order, max(1, math.ceil(len(order) / BATCH))):
                optimizer.zero_grad()
                k, it, v, length = payloads[mode]
                logits = model(k[ix], it[ix], v[ix], length[ix],
                               question[ix], course[ix], context[ix])
                loss = objective(logits, target[ix])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            p = evaluate(model, mode, valid_idx)
            value = metrics(arrays["target"][valid_idx], p)["logloss"]
            curve.append({"epoch": epoch, "validation_logloss": value})
            if value < best_loss - 1e-5:
                best_epoch, best_loss = epoch, value
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(mode, model.backbone_name, learning_rate, "epoch", epoch,
                  "validation", value, flush=True)
            complete = epoch - best_epoch >= args.patience or epoch == max_epochs
            state = {"signature": signature, "epoch": epoch, "complete": complete,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": torch.get_rng_state(), "best_epoch": best_epoch,
                     "best_loss": best_loss, "best_state": best_state, "curve": curve}
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(checkpoint)
            if complete:
                break
        model.load_state_dict(best_state)
        return best_epoch, best_loss, curve

    results = []
    predictions = []
    validation = []
    test_scores = {}
    for mode in ("answer", "mixed"):
        for backbone in ("gru", "perseus_bert"):
            candidates = []
            for lr in args.learning_rates:
                torch.manual_seed(args.seed)
                model = Scorer(backbone, item_count, q_count, c_count).to(device)
                epoch, loss, curve = train(model, mode, lr, args.seed,
                                           args.max_epoch, split["train"], split["valid"])
                candidates.append((loss, lr, epoch, model))
                validation.extend({"mode": mode, "backbone": backbone, "lr": lr, **row}
                                  for row in curve)
            best_loss, best_lr, best_epoch, best_model = min(candidates, key=lambda x: x[0])
            p = evaluate(best_model, mode, split["test"])
            test_scores[(mode, backbone)] = p
            result = {"mode": mode, "backbone": backbone, "selected_lr": best_lr,
                      "selected_epoch": best_epoch, "validation_logloss": best_loss,
                      "test_targets": len(p), "test_students": len(test_users),
                      **metrics(arrays["target"][split["test"]], p)}
            results.append(result)
            print("tested", result, flush=True)
            for ix, prob in zip(split["test"], p):
                predictions.append((mode, backbone, int(ix), int(arrays["user"][ix]),
                                    int(arrays["offering"][ix]), int(arrays["question"][ix]), float(arrays["target_day"][ix]),
                                    int(arrays["target"][ix]), float(prob)))
    with open(output / "metrics.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    with open(output / "validation.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(validation[0]))
        w.writeheader(); w.writerows(validation)
    with gzip.open(output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "backbone", "row_index", "user_id", "offering_id", "question_id",
                    "target_day", "target", "probability"])
        w.writerows(predictions)
    test_index = split["test"]
    y = arrays["target"][test_index].astype(np.float64)
    test_user = arrays["user"][test_index]
    unique_user, user_inverse = np.unique(test_user, return_inverse=True)
    user_counts = np.bincount(user_inverse)
    contrasts = []
    pairs = [(("mixed", "gru"), ("answer", "gru")),
             (("mixed", "perseus_bert"), ("answer", "perseus_bert")),
             (("answer", "perseus_bert"), ("answer", "gru")),
             (("mixed", "perseus_bert"), ("mixed", "gru"))]
    for candidate, reference in pairs:
        candidate_p = np.clip(test_scores[candidate], 1e-6, 1 - 1e-6)
        reference_p = np.clip(test_scores[reference], 1e-6, 1 - 1e-6)
        loss_candidate = -(y * np.log(candidate_p) + (1 - y) * np.log1p(-candidate_p))
        loss_reference = -(y * np.log(reference_p) + (1 - y) * np.log1p(-reference_p))
        difference = loss_candidate - loss_reference
        user_loss_sums = np.bincount(user_inverse, weights=difference)
        boot = np.random.default_rng(2026).integers(len(unique_user), size=(2000, len(unique_user)))
        boot_delta = user_loss_sums[boot].sum(axis=1) / user_counts[boot].sum(axis=1)
        contrasts.append({"candidate": "/".join(candidate), "reference": "/".join(reference),
                          "delta_logloss": float(difference.mean()),
                          "ci_low": float(np.quantile(boot_delta, .025)),
                          "ci_high": float(np.quantile(boot_delta, .975)),
                          "test_targets": len(y), "test_students": len(unique_user)})
    with open(output / "paired_contrasts.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(contrasts[0]))
        w.writeheader(); w.writerows(contrasts)
    protocol = {"input": str(args.input), "input_sha256": input_digest,
                "numpy_version": np.__version__, "torch_version": torch.__version__,
                "pilot_users": args.pilot_users,
                "max_epoch": args.max_epoch, "learning_rates": args.learning_rates,
                "patience": args.patience, "seed": args.seed,
                "split": {k: {"targets": len(v),
                              "students": len(np.unique(arrays["user"][v])),
                              "target_rate": float(arrays["target"][v].mean())}
                          for k, v in split.items()},
                "identical_test_targets": True,
                "unseen_category_policy": "question, course, answer item, and video item unseen in training map to zero embedding; video and answer namespaces are distinct",
                "unseen_target_rates": oov,
                "paired_interval": "2000 percentile bootstrap resamples of students, preserving all their test answers; seed 2026",
                "full_perseus_pipeline": False,
                "note": "Official pinned Perseus history aggregator; same event-encoder design in each independently trained model; not full Perseus system"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(Path(__file__).parent / "grouped_sequence_inputs.npz"))
    parser.add_argument("--output", default=str(ROOT / "work" / "vibe_audit" / "sequence_smoke"))
    parser.add_argument("--pilot-users", type=int, default=30)
    parser.add_argument("--max-epoch", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[.001])
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())

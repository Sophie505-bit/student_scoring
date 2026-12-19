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
    mixed_time = np.zeros((n, WINDOW), np.int64)
    submit = np.zeros((n, WINDOW, 4), np.float32)
    submit_time = np.zeros((n, WINDOW), np.int64)
    mixed_len = np.zeros(n, np.int16)
    submit_len = np.zeros(n, np.int16)
    user, time, question, part, target, count, right = [], [], [], [], [], [], []
    item_vocab = {item: i + 1 for i, item in enumerate(sorted({e[2] for record in records for e in record[7]}))}
    for i, (u, t, q, p, y, c, r, events, sends) in enumerate(records):
        mixed[i] = padded([x[1] for x in events], WINDOW, dim)
        mixed_item[i, :len(events)] = [item_vocab[e[2]] for e in events]
        mixed_time[i, :len(events)] = [e[0] for e in events]
        mixed_len[i] = len(events)
        simple = []
        for st, item, num, good in sends:
            simple.append([good / max(num, 1), np.log1p(num) / 5,
                           np.log1p((t - st) / 1000) / 20, 1.0])
        submit[i] = padded(simple, WINDOW, 4)
        submit_time[i, :len(sends)] = [e[0] for e in sends]
        submit_len[i] = len(sends)
        user.append(u);time.append(t);question.append(q);part.append(p)
        target.append(y);count.append(c);right.append(r)
    np.savez_compressed(output, mixed=mixed, mixed_item=mixed_item, mixed_time=mixed_time,
                        submit=submit, submit_time=submit_time, mixed_len=mixed_len,
                        submit_len=submit_len, user=np.asarray(user), time=np.asarray(time),
                        question=np.asarray(question), part=np.asarray(part, np.int8),
                        target=np.asarray(target, np.int8), prior_answers=np.asarray(count),
                        prior_right=np.asarray(right))
    audit = {**audit, "eligible_targets": n, "eligible_users": len(set(user)),
             "mixed_feature_dimension": dim, "item_vocab_size": len(item_vocab), "window": WINDOW,
             "rule": "target at first bundle enter; label from last recorded respond choice before submit in log order; only history events with timestamp < enter; >=20 prior graded answers"}
    Path(audit_path).write_text(json.dumps({**audit, "actions": action_count,
                                            "sources": source_count}, ensure_ascii=False,
                                           indent=2), encoding="utf-8")
    print(json.dumps({"eligible_targets": n, "eligible_users": len(set(user)),
                      "mixed_dimension": dim, "actions": action_count}, ensure_ascii=False))


if __name__ == "__main__":
    prepare(*sys.argv[1:4])

"""Quantify reconstructed labels and potentially ambiguous EdNet choices."""

import csv
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def run(archive_path, output_path):
    audit = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        questions = {r["question_id"]: r for r in csv.DictReader(
            io.TextIOWrapper(archive.open("questions.csv"), encoding="utf-8-sig"))}
        for filename in sorted(n for n in archive.namelist() if n.startswith("u") and n.endswith(".csv")):
            rows = list(csv.DictReader(io.TextIOWrapper(archive.open(filename), encoding="utf-8-sig")))
            rows.sort(key=lambda r: int(r["timestamp"]))
            seen, active, pending, responses = set(), None, {}, defaultdict(list)
            fresh = False
            previous_graded = []
            start = None
            for row in rows:
                t = int(row["timestamp"])
                action, item = row["action_type"], row["item_id"]
                if action == "enter" and item.startswith("b"):
                    active, start = item, t
                    fresh = item not in seen
                    seen.add(item)
                    pending, responses = {}, defaultdict(list)
                elif action == "respond" and active and item in questions and questions[item]["bundle_id"] == active:
                    pending[item] = (row["user_answer"], t)
                    responses[item].append((t, row["user_answer"]))
                elif action == "submit" and item == active:
                    valid = {q: value for q, value in pending.items() if value[0] in "abcd" and len(value[0]) == 1}
                    if fresh:
                        prior = sum(n for time, n in previous_graded if time < start)
                        audit["first_visit_submitted_bundles"] += 1
                        audit["first_visit_valid_question_labels"] += len(valid)
                        audit["first_visit_invalid_final_choices"] += len(pending) - len(valid)
                        if prior >= 20:
                            audit["eligible_question_labels"] += len(valid)
                            audit["eligible_multiple_respond_labels"] += sum(len(responses[q]) > 1 for q in valid)
                            audit["eligible_tied_final_choices"] += sum(
                                len(responses[q]) > 1 and responses[q][-1][0] == responses[q][-2][0]
                                and responses[q][-1][1] != responses[q][-2][1] for q in valid)
                            audit["eligible_respond_tied_with_submit"] += sum(time == t for _, time in valid.values())
                            audit["eligible_enter_tied_with_submit"] += len(valid) if start == t else 0
                    previous_graded.append((t, len(valid)))
                    active = None
            audit["user_logs"] += 1
    result = dict(audit)
    result["interpretation"] = ("The final valid respond before the first bundle submit is used as the label. "
                                "Multiple respond records are not dropped; timestamp ties may obscure true within-tie order.")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:3])

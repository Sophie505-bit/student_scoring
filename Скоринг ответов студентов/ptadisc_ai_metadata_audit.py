"""Join original PTADisc response and item metadata CSV files by item ID."""

import ast
import collections
import csv
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


def decimal(value):
    try:
        return Decimal(value)
    except (InvalidOperation, TypeError):
        return None


def main(response_path: Path, item_path: Path, output_path: Path) -> None:
    with item_path.open(encoding="utf-8-sig", newline="") as handle:
        item_rows = list(csv.DictReader(handle))
    with response_path.open(encoding="utf-8-sig", newline="") as handle:
        response_rows = list(csv.DictReader(handle))

    item_counts = collections.Counter(r["problem_set_problem_id"] for r in item_rows)
    items = {r["problem_set_problem_id"]: r for r in item_rows}
    item_kp_lengths = collections.Counter()
    invalid_kp = 0
    all_kps = set()
    for row in item_rows:
        try:
            points = ast.literal_eval(row["knowledge_id"])
            if not isinstance(points, list):
                raise ValueError("knowledge_id is not a list")
            item_kp_lengths[len(points)] += 1
            all_kps.update(str(p) for p in points)
        except (ValueError, SyntaxError):
            invalid_kp += 1

    status_full = collections.Counter()
    status_less = collections.Counter()
    status_greater = collections.Counter()
    missing_item = collections.Counter()
    nonnumeric = collections.Counter()
    full_scores = collections.Counter()
    examples = {}
    for row in response_rows:
        meta = items.get(row["problem_set_problem_id"])
        if meta is None:
            missing_item[row["status"]] += 1
            continue
        score = decimal(row["score"])
        full = decimal(meta["full_score"])
        if score is None or full is None:
            nonnumeric[row["status"]] += 1
            continue
        full_scores[str(full)] += 1
        if score == full:
            status_full[row["status"]] += 1
            relation = "equal"
        elif score < full:
            status_less[row["status"]] += 1
            relation = "less"
        else:
            status_greater[row["status"]] += 1
            relation = "greater"
        examples.setdefault(f"{row['status']}:{relation}", {
            "problem_set_problem_id": row["problem_set_problem_id"],
            "score": row["score"],
            "full_score": meta["full_score"],
            "problem_type": row["problem_type"],
            "knowledge_id": meta["knowledge_id"],
        })

    result = {
        "response_rows": len(response_rows),
        "metadata_rows": len(item_rows),
        "metadata_unique_items": len(item_counts),
        "metadata_duplicate_item_ids": sum(n > 1 for n in item_counts.values()),
        "metadata_items_without_responses": len(set(items) - {r["problem_set_problem_id"] for r in response_rows}),
        "response_rows_without_metadata_by_status": dict(missing_item),
        "response_rows_nonnumeric_score_by_status": dict(nonnumeric),
        "status_with_score_equal_full": dict(status_full),
        "status_with_score_less_than_full": dict(status_less),
        "status_with_score_greater_than_full": dict(status_greater),
        "response_full_score_counts": dict(full_scores),
        "metadata_knowledge_point_count_per_item": dict(item_kp_lengths),
        "metadata_unique_knowledge_points": len(all_kps),
        "metadata_invalid_knowledge_lists": invalid_kp,
        "examples": examples,
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

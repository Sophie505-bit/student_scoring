"""Describe the exact EdNet archives used in the published experiments."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path


def describe(path):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        users = sorted(n for n in names if n.startswith("u") and n.endswith(".csv"))
        metadata = sorted(set(names) - set(users))
        return {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size, "user_logs": len(users),
                "metadata_files": metadata,
                "questions_sha256": hashlib.sha256(archive.read("questions.csv")).hexdigest(),
                "user_filename_list_sha256": hashlib.sha256("\n".join(users).encode()).hexdigest(),
                "users": users}


def run(regions, extended, output):
    a, b = describe(regions), describe(extended)
    ua, ub = set(a.pop("users")), set(b.pop("users"))
    report = {"ednet_regions": a, "ednet_extended": b,
              "user_overlap": len(ua & ub), "regions_only": len(ua - ub),
              "extended_only": len(ub - ua),
              "interpretation": "These are distinct selected cohorts, not nested archives."}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*sys.argv[1:4])

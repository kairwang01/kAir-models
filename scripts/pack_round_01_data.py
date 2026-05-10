"""Pack Round-1 raw sources into processed shards + manifests.

Three sources -> three sibling output dirs.

Usage:
    python3 scripts/pack_round_01_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kair_models.training.pack_data import pack_source

REPO = Path(__file__).resolve().parents[1]

PLAN = [
    {
        "source_id": "synthetic_easy",
        "raw_path":  REPO / "data/raw/synthetic/synthetic_easy.jsonl",
        "out_dir":   REPO / "data/processed/synthetic/easy",
    },
    {
        "source_id": "tool_specific_balance",
        "raw_path":  REPO / "data/raw/synthetic/tool_specific_balance.jsonl",
        "out_dir":   REPO / "data/processed/tool_specific",
    },
    {
        "source_id": "runtime_enriched_v1",
        "raw_path":  REPO / "data/processed/runtime_round0/phase1-closure-baseline-v1/runtime_enriched_train.jsonl",
        "out_dir":   REPO / "data/processed/runtime/runtime_enriched_v1",
    },
]


def main() -> int:
    summary = {"sources": []}
    for p in PLAN:
        print(f"[pack] {p['source_id']}: {p['raw_path']} -> {p['out_dir']}", file=sys.stderr)
        m = pack_source(source_id=p["source_id"], raw_path=p["raw_path"], out_dir=p["out_dir"])
        summary["sources"].append({
            "source_id": m["source_id"],
            "total_rows": m["total_rows"],
            "n_shards":   m["n_shards"],
            "manifest":   str(p["out_dir"] / "manifest.json"),
        })
        print(f"  -> {m['total_rows']} rows in {m['n_shards']} shards", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

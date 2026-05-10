#!/usr/bin/env python3
"""Re-apply canonical_output_adapter to an existing base_smoke_predictions.jsonl
and overwrite the predictions file + base_schema_violation_report.json.

Useful when only the adapter (not the decoder) was changed — saves re-running model
inference. The raw_text on each row is the source of truth.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kair_models.inference import canonical_adapter  # noqa: E402
from kair_models.inference.base_smoke_runner import _summarize  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="artifacts/reports/base")
    args = p.parse_args()

    d = Path(args.in_dir)
    pred_path = d / "base_smoke_predictions.jsonl"
    rep_path  = d / "base_schema_violation_report.json"

    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_rows = []
    for r in rows:
        ad = canonical_adapter.adapt(r["raw_text"])
        r["prediction"]    = ad["prediction"]
        r["violations"]    = ad["violations"]
        r["schema_locked"] = ad["schema_locked"]
        new_rows.append(r)

    with pred_path.open("w", encoding="utf-8") as f:
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = _summarize(new_rows)
    summary["source_file"] = "(re-applied adapter on existing predictions)"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    a = summary["acceptance"]
    return 0 if all(a.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

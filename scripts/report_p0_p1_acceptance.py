#!/usr/bin/env python3
"""Compose the final 6-criterion acceptance report from on-disk artifacts only.

The user's directive (P0+P1 acceptance, all 6 must hold):
  1. base_schema_violation_report.json generated
  2. 100 base smoke all pass schema validation
  3. schema-extra fields = 0
  4. message.compose_send 100% uses frozen keys (recipient/message_body/send_now)
  5. baseline prediction dump 3-piece set: dev/test/runtime_replay
  6. base_gate_report.json carries an explicit verdict (and is from real predictions, not mock)

Reads JSON files only — no model invocation. Safe to run repeatedly.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "artifacts/reports/base"


def _load(p: Path) -> dict | list | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    smoke = _load(BASE_DIR / "base_schema_violation_report.json")
    metrics_doc = _load(BASE_DIR / "base_metrics_raw.json")
    gate = _load(BASE_DIR / "base_gate_report.json")
    failures = _load(BASE_DIR / "base_top50_failures.json")

    crit_1 = bool(smoke)
    crit_2 = bool(smoke and smoke.get("acceptance", {}).get("all_pass_schema_validation"))
    crit_3 = bool(smoke and smoke.get("acceptance", {}).get("extra_field_count_zero"))
    crit_4 = bool(smoke and smoke.get("acceptance", {}).get("message_frozen_keys_100_pct"))
    sources = (BASE_DIR / "base_dev_predictions.jsonl",
               BASE_DIR / "base_test_predictions.jsonl",
               BASE_DIR / "base_runtime_replay_predictions.jsonl")
    crit_5 = all(p.exists() and p.stat().st_size > 0 for p in sources)
    crit_6 = bool(gate and gate.get("verdict") in ("PASS", "FAIL")
                  and gate.get("mock") is False)

    crit_6_pass_for_round_1 = bool(gate and gate.get("verdict") == "PASS")

    out = {
        "criteria": {
            "1_base_schema_violation_report_exists":      crit_1,
            "2_smoke_100_all_pass_schema_validation":     crit_2,
            "3_schema_extra_field_count_zero":            crit_3,
            "4_message_compose_send_frozen_keys_100pct":  crit_4,
            "5_baseline_dump_three_pieces_present":       crit_5,
            "6_base_gate_report_verdict_real_not_mock":   crit_6,
        },
        "all_acceptance_criteria_pass":  all(
            [crit_1, crit_2, crit_3, crit_4, crit_5, crit_6]
        ),
        "round_1_pre_gate": {
            "base_schema_lock_pass": (
                gate.get("base_schema_lock_pass") if gate else None
            ),
            "gate_verdict": gate.get("verdict") if gate else None,
            "released_for_round_1": all(
                [crit_1, crit_2, crit_3, crit_4, crit_5,
                 crit_6_pass_for_round_1,
                 (gate.get("base_schema_lock_pass") if gate else False)]
            ),
        },
        "smoke": smoke,
        "gate": gate,
        "metrics_summary": (metrics_doc.get("combined") if metrics_doc else None),
        "n_top_failures": len(failures) if isinstance(failures, list) else None,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    out_path = BASE_DIR / "p0_p1_acceptance.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0 if out["all_acceptance_criteria_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

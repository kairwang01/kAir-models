"""Apply a gate config (YAML) to one or more eval reports (JSON) and print PASS or FAIL.

Exit code:
    0   all gates passed
    1   at least one gate failed
    2   missing input or malformed config

Gate config sketch:
    gates:
      - metric: json_validity            min: 0.99            from: router
      - metric: tool_accuracy            min: 0.80            from: router
      - metric: per_tool_macro_f1        min: 0.75            from: router
      - metric: clarification_precision  min: 0.75            from: router
      - metric: clarification_recall     min: 0.70            from: router
      - metric: accepted_path_hit_at_1   min: 0.65            from: replay
      - metric: completed_path_hit_at_1  min: 0.55            from: replay
      - metric: not_aligned_delta        max: 0.0             from: replay
      - metric: ece                      max: 0.06            from: calibration

The report sources are passed via --router/--replay/--calibration.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import yaml  # type: ignore


def _get(report: dict, metric: str):
    if metric in report:
        return report[metric]
    # nested lookups for f1
    if metric in report.get("per_tool_f1", {}):
        return report["per_tool_f1"][metric].get("f1")
    return None


def evaluate(gate_cfg: dict, reports: dict[str, dict]) -> tuple[bool, list[dict]]:
    results: list[dict] = []
    all_pass = True
    for gate in gate_cfg.get("gates", []):
        src = gate.get("from", "router")
        report = reports.get(src)
        if report is None:
            results.append({"metric": gate["metric"], "from": src,
                            "status": "MISSING_REPORT", "passed": False})
            all_pass = False
            continue
        val = _get(report, gate["metric"])
        passed = True
        reason = "ok"
        if val is None:
            passed = False
            reason = "metric not found in report"
        else:
            if "min" in gate and val < gate["min"]:
                passed = False
                reason = f"value {val} < min {gate['min']}"
            if "max" in gate and val > gate["max"]:
                passed = False
                reason = f"value {val} > max {gate['max']}"
        results.append({
            "metric": gate["metric"], "from": src, "value": val,
            "min": gate.get("min"), "max": gate.get("max"),
            "passed": passed, "reason": reason,
        })
        if not passed:
            all_pass = False
    return all_pass, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",      type=Path, required=True, help="gate yaml")
    ap.add_argument("--router",      type=Path, default=None)
    ap.add_argument("--replay",      type=Path, default=None)
    ap.add_argument("--calibration", type=Path, default=None)
    ap.add_argument("--out",         type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    reports: dict[str, dict] = {}
    for src, p in (("router", args.router), ("replay", args.replay), ("calibration", args.calibration)):
        if p is not None:
            reports[src] = json.loads(p.read_text())

    all_pass, results = evaluate(cfg, reports)

    summary = {
        "config": str(args.config),
        "all_pass": all_pass,
        "gates": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n" + ("PASS" if all_pass else "FAIL"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

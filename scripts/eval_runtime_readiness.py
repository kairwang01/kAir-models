#!/usr/bin/env python3
"""Evaluate runtime-derived bundle plumbing and training readiness."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml  # type: ignore


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bool_result(name: str, passed: bool, detail) -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--router-report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    bundle_dir = args.bundle_dir

    stats = _load_json(bundle_dir / "dataset_stats.json")
    validation = _load_json(bundle_dir / "validation_report.json")
    trace = _load_json(bundle_dir / "runtime_trace_ledger.json")
    corpus = _load_json(bundle_dir / "runtime_replay_corpus.json")
    enrichment = _load_json(bundle_dir / "runtime_enrichment_report.json")
    router = _load_json(args.router_report)
    rows = _load_jsonl(bundle_dir / "runtime_rows_all.jsonl")

    split_rows = {
        "train": _load_jsonl(bundle_dir / "train.jsonl"),
        "dev": _load_jsonl(bundle_dir / "dev.jsonl"),
        "test": _load_jsonl(bundle_dir / "test.jsonl"),
    }

    rows_total = len(rows)
    sessions_total = len(corpus.get("sessions", []))
    per_tool = Counter(row["label"]["tool"] for row in rows)
    tool_mix = {
        tool: {
            "clarification": sum(1 for row in rows if row["label"]["tool"] == tool and row["label"]["needs_clarification"]),
            "non_clarification": sum(1 for row in rows if row["label"]["tool"] == tool and not row["label"]["needs_clarification"]),
        }
        for tool in cfg["training_readiness"]["required_tools"]
    }
    mapped_terminal = Counter(
        row.get("runtime_bridge", {}).get("mapped_terminal_outcome", "unknown")
        for row in rows
    )
    feedback_count = sum(1 for row in rows if row.get("runtime_bridge", {}).get("feedback_kinds"))
    execution_return_count = sum(1 for row in rows if row.get("runtime_bridge", {}).get("execution_return_count"))
    clarification_resolved_count = sum(
        1 for row in rows if row.get("runtime_bridge", {}).get("clarification_resolved")
    )

    split_row_ids = {row["id"] for split in split_rows.values() for row in split}
    mapped_split_row_ids = {
        mapping["row_id"]
        for mapping in trace.get("mappings", [])
        if mapping.get("split") in {"train", "dev", "test"}
    }
    baseline_versions = {
        manifest["baseline_artifact_version"],
        corpus.get("baselineArtifactVersion"),
        *(mapping.get("baseline_artifact_version") for mapping in trace.get("mappings", [])),
    }
    baseline_versions.discard(None)

    plumbing_checks = [
        _bool_result(
            "schema_valid",
            validation.get("failed", 0) == 0,
            {"failed": validation.get("failed", 0), "total": validation.get("total", 0)},
        ),
        _bool_result(
            "split_integrity",
            rows_total == stats.get("total_after_dedup") == sum(len(rows) for rows in split_rows.values())
            and all(len(rows) > 0 for rows in split_rows.values()),
            {
                "rows_total": rows_total,
                "stats_total_after_dedup": stats.get("total_after_dedup"),
                "split_sizes": {name: len(rows) for name, rows in split_rows.items()},
            },
        ),
        _bool_result(
            "bundle_traceability",
            split_row_ids == mapped_split_row_ids and len(baseline_versions) == 1,
            {
                "bundle_row_ids": len(split_row_ids),
                "trace_row_ids": len(mapped_split_row_ids),
                "baseline_versions": sorted(baseline_versions),
            },
        ),
        _bool_result(
            "grammar_safe_infer",
            router.get("json_validity", 0.0) >= cfg["plumbing"]["min_json_validity"],
            {
                "json_validity": router.get("json_validity", 0.0),
                "min_json_validity": cfg["plumbing"]["min_json_validity"],
            },
        ),
    ]

    readiness_cfg = cfg["training_readiness"]
    readiness_checks = [
        _bool_result(
            "min_sessions_met",
            sessions_total >= readiness_cfg["min_sessions"],
            {"sessions_total": sessions_total, "min_sessions": readiness_cfg["min_sessions"]},
        ),
        _bool_result(
            "min_rows_met",
            rows_total >= readiness_cfg["min_rows"],
            {"rows_total": rows_total, "min_rows": readiness_cfg["min_rows"]},
        ),
        _bool_result(
            "min_tool_coverage_met",
            all(per_tool.get(tool, 0) > 0 for tool in readiness_cfg["required_tools"])
            and (
                not readiness_cfg.get("require_tool_clarification_mix")
                or all(mix["clarification"] > 0 and mix["non_clarification"] > 0 for mix in tool_mix.values())
            ),
            {"per_tool": {tool: per_tool.get(tool, 0) for tool in readiness_cfg["required_tools"]}, "tool_mix": tool_mix},
        ),
        _bool_result(
            "min_outcome_diversity_met",
            all(mapped_terminal.get(outcome, 0) > 0 for outcome in readiness_cfg["required_terminal_outcomes"]),
            {
                "mapped_terminal_outcome_distribution": dict(mapped_terminal),
                "required_terminal_outcomes": readiness_cfg["required_terminal_outcomes"],
            },
        ),
        _bool_result(
            "min_feedback_coverage_met",
            feedback_count >= readiness_cfg["min_feedback_selection_count"]
            and (not readiness_cfg["require_dev_feedback"] or enrichment["dev"]["feedback_selection_count"] > 0)
            and (not readiness_cfg["require_test_feedback"] or enrichment["test"]["feedback_selection_count"] > 0),
            {
                "feedback_selection_count": feedback_count,
                "min_feedback_selection_count": readiness_cfg["min_feedback_selection_count"],
                "dev_feedback_selection_count": enrichment["dev"]["feedback_selection_count"],
                "test_feedback_selection_count": enrichment["test"]["feedback_selection_count"],
            },
        ),
        _bool_result(
            "min_return_foldback_coverage_met",
            execution_return_count >= readiness_cfg["min_execution_return_count"]
            and (not readiness_cfg["require_dev_execution_return"] or enrichment["dev"]["execution_return_count"] > 0)
            and (not readiness_cfg["require_test_execution_return"] or enrichment["test"]["execution_return_count"] > 0),
            {
                "execution_return_count": execution_return_count,
                "min_execution_return_count": readiness_cfg["min_execution_return_count"],
                "dev_execution_return_count": enrichment["dev"]["execution_return_count"],
                "test_execution_return_count": enrichment["test"]["execution_return_count"],
            },
        ),
        _bool_result(
            "min_clarification_resolved_met",
            clarification_resolved_count >= readiness_cfg["min_clarification_resolved_count"]
            and (
                not readiness_cfg["require_dev_clarification_resolved"]
                or enrichment["dev"]["clarification_resolved_count"] > 0
            )
            and (
                not readiness_cfg["require_test_clarification_resolved"]
                or enrichment["test"]["clarification_resolved_count"] > 0
            ),
            {
                "clarification_resolved_count": clarification_resolved_count,
                "min_clarification_resolved_count": readiness_cfg["min_clarification_resolved_count"],
                "dev_clarification_resolved_count": enrichment["dev"]["clarification_resolved_count"],
                "test_clarification_resolved_count": enrichment["test"]["clarification_resolved_count"],
            },
        ),
    ]

    report = {
        "config": str(args.config.resolve()),
        "bundle_dir": str(bundle_dir.resolve()),
        "baseline_artifact_version": manifest["baseline_artifact_version"],
        "policy_version": manifest["policy_version"],
        "sessions_total": sessions_total,
        "rows_total": rows_total,
        "per_tool_coverage": {tool: per_tool.get(tool, 0) for tool in readiness_cfg["required_tools"]},
        "tool_clarification_mix": tool_mix,
        "mapped_terminal_outcome_distribution": dict(mapped_terminal),
        "feedback_coverage_count": feedback_count,
        "execution_return_coverage_count": execution_return_count,
        "clarification_resolved_count": clarification_resolved_count,
        "plumbing_pass": {
            "all_pass": all(check["passed"] for check in plumbing_checks),
            "checks": plumbing_checks,
        },
        "training_readiness_pass": {
            "all_pass": all(check["passed"] for check in readiness_checks),
            "checks": readiness_checks,
        },
        "split_coverage": enrichment,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        f"\nPLUMBING={'PASS' if report['plumbing_pass']['all_pass'] else 'FAIL'} "
        f"TRAINING_READINESS={'PASS' if report['training_readiness_pass']['all_pass'] else 'FAIL'}"
    )
    return 0 if report["plumbing_pass"]["all_pass"] and report["training_readiness_pass"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

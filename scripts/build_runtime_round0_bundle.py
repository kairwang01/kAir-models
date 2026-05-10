#!/usr/bin/env python3
"""Build a canonical runtime-derived round-0 dataset bundle."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kair_models.datasets.pack_round_data import main as pack_round_data_main
from kair_models.datasets.validate_jsonl import main as validate_jsonl_main


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _runtime_enrichment_summary(rows: list[dict]) -> dict:
    terminal = Counter(row.get("runtime_bridge", {}).get("mapped_terminal_outcome", "unknown") for row in rows)
    feedback = Counter(row.get("runtime_bridge", {}).get("mapped_feedback_signal", "none") for row in rows)
    foldback = Counter(row.get("runtime_bridge", {}).get("mapped_return_foldback", "unknown") for row in rows)
    direct_slot = Counter(row.get("runtime_bridge", {}).get("direct_slot_decision", "unknown") for row in rows)
    return {
        "total": len(rows),
        "mapped_terminal_outcome_distribution": dict(terminal),
        "mapped_feedback_signal_distribution": dict(feedback),
        "mapped_return_foldback_distribution": dict(foldback),
        "direct_slot_decision_distribution": dict(direct_slot),
        "clarification_resolved_count": sum(
            1 for row in rows if row.get("runtime_bridge", {}).get("clarification_resolved")
        ),
        "feedback_selection_count": sum(
            1 for row in rows if row.get("runtime_bridge", {}).get("feedback_kinds")
        ),
        "execution_return_count": sum(
            1 for row in rows if row.get("runtime_bridge", {}).get("execution_return_count")
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/runtime/phase1_closure_runtime_round0.yaml"),
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/processed/runtime_round0"),
    )
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--dev", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    baseline_version = manifest["baseline_artifact_version"]
    bundle_dir = args.out_root / baseline_version
    bundle_dir.mkdir(parents=True, exist_ok=True)

    trace_ledger = bundle_dir / "runtime_trace_ledger.json"
    raw_rows = bundle_dir / "runtime_rows_all.jsonl"
    enriched_train = bundle_dir / "runtime_enriched_train.jsonl"
    enriched_dev = bundle_dir / "runtime_enriched_dev.jsonl"
    enriched_test = bundle_dir / "runtime_enriched_test.jsonl"
    enrichment_report = bundle_dir / "runtime_enrichment_report.json"
    stats = bundle_dir / "dataset_stats.json"
    validation = bundle_dir / "validation_report.json"
    manifest_copy = bundle_dir / "runtime_source_manifest.yaml"
    baseline_copy = bundle_dir / "matching_kernel_baseline.json"
    corpus_copy = bundle_dir / "runtime_replay_corpus.json"

    pack_args = [
        "--runtime-source-manifest", str(args.manifest),
        "--out-dir", str(bundle_dir),
        "--stats-out", str(stats),
        "--trace-ledger-out", str(trace_ledger),
        "--raw-rows-out", str(raw_rows),
        "--train", str(args.train),
        "--dev", str(args.dev),
        "--test", str(args.test),
        "--seed", str(args.seed),
    ]
    pack_round_data_main(pack_args)

    validate_args = [
        str(raw_rows),
        str(bundle_dir / "train.jsonl"),
        str(bundle_dir / "dev.jsonl"),
        str(bundle_dir / "test.jsonl"),
        "--report", str(validation),
    ]
    rc = validate_jsonl_main(validate_args)
    if rc != 0:
        return rc

    split_rows = {
        "train": _load_jsonl(bundle_dir / "train.jsonl"),
        "dev": _load_jsonl(bundle_dir / "dev.jsonl"),
        "test": _load_jsonl(bundle_dir / "test.jsonl"),
    }
    _write_jsonl(enriched_train, split_rows["train"])
    _write_jsonl(enriched_dev, split_rows["dev"])
    _write_jsonl(enriched_test, split_rows["test"])
    enrichment_report.write_text(
        json.dumps(
            {
                "train": _runtime_enrichment_summary(split_rows["train"]),
                "dev": _runtime_enrichment_summary(split_rows["dev"]),
                "test": _runtime_enrichment_summary(split_rows["test"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_copy.write_text(args.manifest.read_text(encoding="utf-8"), encoding="utf-8")
    baseline_path = Path(manifest["baseline_artifact"])
    corpus_path = Path(manifest["replay_snapshot_corpus"])
    baseline_copy.write_text(baseline_path.read_text(encoding="utf-8"), encoding="utf-8")
    corpus_copy.write_text(corpus_path.read_text(encoding="utf-8"), encoding="utf-8")

    summary = {
        "bundle_dir": str(bundle_dir.resolve()),
        "baseline_artifact_version": baseline_version,
        "policy_version": manifest["policy_version"],
        "replay_export_schema_version": manifest["replay_export_schema_version"],
        "files": {
            "train": str((bundle_dir / "train.jsonl").resolve()),
            "dev": str((bundle_dir / "dev.jsonl").resolve()),
            "test": str((bundle_dir / "test.jsonl").resolve()),
            "runtime_rows_all": str(raw_rows.resolve()),
            "dataset_stats": str(stats.resolve()),
            "validation_report": str(validation.resolve()),
            "runtime_trace_ledger": str(trace_ledger.resolve()),
            "runtime_enriched_train": str(enriched_train.resolve()),
            "runtime_enriched_dev": str(enriched_dev.resolve()),
            "runtime_enriched_test": str(enriched_test.resolve()),
            "runtime_enrichment_report": str(enrichment_report.resolve()),
            "runtime_source_manifest": str(manifest_copy.resolve()),
            "matching_kernel_baseline": str(baseline_copy.resolve()),
            "runtime_replay_corpus": str(corpus_copy.resolve()),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

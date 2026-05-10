"""Validate a JSONL file against data/schemas/router_sample.schema.json.

Exits 0 if every line passes. Exits 2 if any line fails. Writes a per-line report
to --report (default: stderr summary only).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

from kair_models.contracts import ROUTER_SAMPLE_SCHEMA, REASON_CODES_BY_TOOL, CROSS_TOOL_REASON_CODES, CLARIFICATION_MAX_CHARS


def _validator():
    import jsonschema
    schema = json.loads(ROUTER_SAMPLE_SCHEMA.read_text())
    return jsonschema.Draft202012Validator(schema)


def _semantic_check(sample: dict) -> list[str]:
    """Schema covers structure; this enforces the cross-field rules from labels.yaml."""
    errs: list[str] = []
    label = sample.get("label", {})
    tool = label.get("tool")
    rc = label.get("reason_code")
    if tool in REASON_CODES_BY_TOOL:
        allowed = set(REASON_CODES_BY_TOOL[tool]) | set(CROSS_TOOL_REASON_CODES)
        if rc not in allowed:
            errs.append(f"reason_code {rc!r} not in vocabulary for tool {tool}")
    if label.get("clarification_question") and len(label["clarification_question"]) > CLARIFICATION_MAX_CHARS:
        errs.append(f"clarification_question exceeds {CLARIFICATION_MAX_CHARS} chars")
    return errs


def validate_path(path: Path) -> tuple[int, int, list[dict]]:
    v = _validator()
    total = 0
    failed = 0
    failures: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            try:
                sample = json.loads(raw)
            except json.JSONDecodeError as e:
                failed += 1
                failures.append({"line": lineno, "error": f"JSONDecodeError: {e}"})
                continue
            errs = [str(e.message) for e in v.iter_errors(sample)]
            errs.extend(_semantic_check(sample))
            if errs:
                failed += 1
                failures.append({"line": lineno, "id": sample.get("id"), "errors": errs[:5]})
    return total, failed, failures


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args(argv)
    grand_total = 0
    grand_failed = 0
    per_file: list[dict] = []
    all_failures: list[dict] = []
    for path in args.paths:
        total, failed, failures = validate_path(path)
        grand_total += total
        grand_failed += failed
        per_file.append({
            "file": str(path),
            "total": total,
            "failed": failed,
            "failures": failures,
        })
        for fl in failures:
            all_failures.append({"file": str(path), **fl})
        print(f"{path}: {total - failed}/{total} valid"
              + (f"  ({failed} failed)" if failed else "  OK"))
        for fl in failures[:5]:
            print(f"  line {fl.get('line')}: {fl}")
    print(f"TOTAL: {grand_total - grand_failed}/{grand_total} valid; "
          f"validity = {((grand_total - grand_failed) / grand_total) if grand_total else 1.0:.4f}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "total": grand_total,
            "failed": grand_failed,
            "files": per_file,
            "failures": all_failures,
        }, ensure_ascii=False, indent=2))
    return 0 if grand_failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

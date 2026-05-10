"""base_smoke_runner — REAL base-model inference + canonical_output_adapter, 100 prompts.

Selects 100 prompts stratified across 5 tools and clarification yes/no, decodes them
through the local Qwen3.5-0.8B base via HF transformers, then routes each output
through canonical_output_adapter and produces:

  - base_smoke_predictions.jsonl     one line per prompt with raw_text + adapter result
  - base_schema_violation_report.json structured tally of violations + acceptance bools

This script does NOT mock. If the model can't be loaded, it errors out — there is
no silent fallback. The whole point of P0 is to measure the truth.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from kair_models.contracts import TOOL_IDS
from kair_models.inference import canonical_adapter, hf_decoder, router_prompt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _stratified_sample(rows: list[dict], n_total: int, seed: int) -> list[dict]:
    """Stratify by tool then by clarification flag. n_total must be divisible by 5."""
    rng = random.Random(seed)
    per_tool = n_total // len(TOOL_IDS)
    by_tool: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tool[r["label"]["tool"]].append(r)

    picked: list[dict] = []
    for tool in TOOL_IDS:
        pool = list(by_tool.get(tool, []))
        rng.shuffle(pool)
        clar = [r for r in pool if r["label"]["needs_clarification"]]
        non_clar = [r for r in pool if not r["label"]["needs_clarification"]]
        n_clar_target = per_tool // 2
        n_non_clar_target = per_tool - n_clar_target
        chosen = clar[:n_clar_target] + non_clar[:n_non_clar_target]
        # Top up if a class was empty.
        if len(chosen) < per_tool:
            remaining = [r for r in pool if r not in chosen]
            chosen.extend(remaining[: per_tool - len(chosen)])
        picked.extend(chosen[:per_tool])
    rng.shuffle(picked)
    return picked


def _run(rows: list[dict], *, with_examples: bool, max_new_tokens: int) -> list[dict]:
    out = []
    for i, row in enumerate(rows, 1):
        utt = row["utterance"]
        msgs = router_prompt.build_messages(utt, with_examples=with_examples)
        try:
            dec = hf_decoder.decode_chat(msgs, max_new_tokens=max_new_tokens, temperature=0.0)
            raw, latency, n_in, n_out = dec.text, dec.latency_ms, dec.n_in_tokens, dec.n_out_tokens
        except Exception as e:  # noqa: BLE001
            raw, latency, n_in, n_out = "", 0, 0, 0
            print(f"[{i}/{len(rows)}] DECODE ERROR id={row['id']}: {e}", file=sys.stderr)

        adapt_res = canonical_adapter.adapt(raw)
        rec = {
            "id": row["id"],
            "utterance": utt,
            "expected_tool": row["label"]["tool"],
            "expected_needs_clarification": row["label"]["needs_clarification"],
            "raw_text": raw,
            "prediction": adapt_res["prediction"],
            "violations": adapt_res["violations"],
            "schema_locked": adapt_res["schema_locked"],
            "latency_ms": latency,
            "n_in_tokens": n_in,
            "n_out_tokens": n_out,
        }
        out.append(rec)
        if i % 10 == 0 or i == len(rows):
            print(f"  [{i}/{len(rows)}] schema_locked_so_far="
                  f"{sum(1 for r in out if r['schema_locked'])}/{len(out)}",
                  file=sys.stderr)
    return out


def _summarize(records: list[dict]) -> dict:
    n = len(records)
    locked = sum(1 for r in records if r["schema_locked"])

    # Frozen-keys check applies to ANY prediction whose tool == message.compose_send,
    # regardless of expected_tool. The user's contract: "message.compose_send 的输出
    # 100% 使用 frozen key" — this is about the OUTPUT, not the gold.
    msg_predictions = [
        r for r in records
        if r["schema_locked"] and r["prediction"] is not None
        and r["prediction"].get("tool") == "message.compose_send"
    ]
    msg_compliance_count = sum(
        1 for r in msg_predictions
        if isinstance(r["prediction"].get("args"), dict)
        and set(r["prediction"]["args"].keys()) == {"recipient", "message_body", "send_now"}
    )
    # Also report the expected-tool breakdown for analysis context.
    msg_records = [r for r in records if r["expected_tool"] == "message.compose_send"]
    msg_locked = [r for r in msg_records if r["schema_locked"]]

    # Violation tally — bucketed by typed code prefix.
    type_counts: Counter = Counter()
    for r in records:
        for v in r["violations"]:
            # Bucket by prefix up to first ':' or '[' for readability.
            for sep in (":", "["):
                if sep in v:
                    bucket = v.split(sep)[0].rstrip("[")
                    break
            else:
                bucket = v
            type_counts[bucket] += 1

    # Schema-extra (out-of-frozen) field count: extra_label_key + extra_arg_key + unknown_arg.
    extra_field_violations = sum(
        type_counts.get(k, 0) for k in ("extra_label_key", "extra_arg_key", "unknown_arg")
    )

    # Tool-coverage and clarification-coverage of the 100 sample.
    tool_coverage = Counter(r["expected_tool"] for r in records)
    clar_coverage = Counter(r["expected_needs_clarification"] for r in records)

    msg_frozen_keys_compliance_pct = (
        100.0 * msg_compliance_count / len(msg_predictions) if msg_predictions else 0.0
    )

    return {
        "total_samples": n,
        "schema_locked_count": locked,
        "schema_locked_pct": round(100.0 * locked / n, 2) if n else 0.0,
        "tool_coverage": dict(tool_coverage),
        "clarification_coverage": {
            "needs_clarification_true": clar_coverage.get(True, 0),
            "needs_clarification_false": clar_coverage.get(False, 0),
        },
        "violation_type_counts": dict(type_counts),
        "schema_extra_fields_count": extra_field_violations,
        "message_compose_send": {
            "n_predictions_with_tool_msg":  len(msg_predictions),
            "n_uses_frozen_keys_only":      msg_compliance_count,
            "frozen_keys_compliance_pct":   round(msg_frozen_keys_compliance_pct, 2),
            "n_in_smoke_expected":          len(msg_records),
            "n_schema_locked_when_expected": len(msg_locked),
        },
        "acceptance": {
            "all_pass_schema_validation":   locked == n and n > 0,
            "extra_field_count_zero":       extra_field_violations == 0,
            "message_frozen_keys_100_pct":  msg_frozen_keys_compliance_pct == 100.0
                                            and len(msg_records) > 0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/processed/dev.jsonl",
                   help="JSONL pool to stratify-sample 100 utterances from.")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--with-examples", action="store_true", default=True,
                   help="Include 4 few-shot examples in the prompt (default: yes).")
    p.add_argument("--no-examples", dest="with_examples", action="store_false")
    p.add_argument("--out-dir", default="artifacts/reports/base")
    p.add_argument("--model-path", default="base/qwen35_08b/hf_cache_link")
    args = p.parse_args(argv)

    src = Path(args.source)
    rows = _load_jsonl(src)
    sampled = _stratified_sample(rows, args.n, args.seed)
    if len(sampled) != args.n:
        print(f"WARN: stratified sample returned {len(sampled)} of {args.n}", file=sys.stderr)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading model from {args.model_path} ...", file=sys.stderr)
    hf_decoder.load(args.model_path)
    print(f"Decoding {len(sampled)} prompts ...", file=sys.stderr)
    records = _run(sampled, with_examples=args.with_examples, max_new_tokens=args.max_new_tokens)

    pred_path = out_dir / "base_smoke_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = _summarize(records)
    summary["source_file"] = str(src)
    summary["model_path"] = args.model_path
    summary["with_examples"] = args.with_examples
    summary["seed"] = args.seed

    rep_path = out_dir / "base_schema_violation_report.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\npredictions: {pred_path}")
    print(f"report:      {rep_path}")
    # Exit non-zero if not all 3 acceptance bools pass — so CI / smoke chain fails honestly.
    a = summary["acceptance"]
    return 0 if all(a.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""base_baseline_predict — produce REAL pre-train base predictions for evaluation.

For each input source (dev / test / runtime_replay), decodes the BASE Qwen3.5-0.8B
through the prompt + adapter pipeline, and writes a `prediction_with_truth` JSONL
that is directly consumable by eval_router_metrics + eval_calibration.

Output line shape (per record):
  {
    "id": "...",
    "utterance": "...",
    "truth": <full label dict from gold>,
    "prediction": <canonical label dict OR null>,
    "raw_text": "...",
    "violations": [...],
    "schema_locked": bool,
    "latency_ms": int,
    "n_in_tokens": int,
    "n_out_tokens": int,
  }

This mirrors the schema the existing eval_router_metrics expects (it reads `prediction`
+ `truth` per row when both are present).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from kair_models.inference import canonical_adapter, hf_decoder, router_prompt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _decode_one(utt: str, *, with_examples: bool, max_new_tokens: int) -> dict[str, Any]:
    msgs = router_prompt.build_messages(utt, with_examples=with_examples)
    try:
        dec = hf_decoder.decode_chat(msgs, max_new_tokens=max_new_tokens, temperature=0.0)
        raw, latency, n_in, n_out = dec.text, dec.latency_ms, dec.n_in_tokens, dec.n_out_tokens
    except Exception as e:  # noqa: BLE001
        raw, latency, n_in, n_out = "", 0, 0, 0
        print(f"DECODE ERROR utt={utt!r}: {e}", file=sys.stderr)
    ad = canonical_adapter.adapt(raw)
    return {
        "raw_text": raw,
        "prediction": ad["prediction"],
        "violations": ad["violations"],
        "schema_locked": ad["schema_locked"],
        "latency_ms": latency,
        "n_in_tokens": n_in,
        "n_out_tokens": n_out,
    }


def _run_source(rows: list[dict], out_path: Path, *,
                with_examples: bool, max_new_tokens: int, log_every: int = 25) -> None:
    n = len(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    locked = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            d = _decode_one(row["utterance"], with_examples=with_examples,
                            max_new_tokens=max_new_tokens)
            truth = row.get("label", {}) or {}
            pred  = d["prediction"] or {}
            rec = {
                # P1-required surface fields (do not rename — the integrity audit reads them).
                "sample_id":                 row["id"],
                "id":                        row["id"],  # alias for legacy eval readers
                "utterance":                 row["utterance"],
                "raw_text":                  d["raw_text"],
                "parsed_output":             d["prediction"],
                "gold_tool":                 truth.get("tool"),
                "pred_tool":                 pred.get("tool") if isinstance(pred, dict) else None,
                "gold_args":                 truth.get("args"),
                "pred_args":                 pred.get("args") if isinstance(pred, dict) else None,
                "gold_needs_clarification":  truth.get("needs_clarification"),
                "pred_needs_clarification":  pred.get("needs_clarification") if isinstance(pred, dict) else None,
                "confidence":                pred.get("confidence") if isinstance(pred, dict) else None,
                "repair_flags":              d["violations"],
                "schema_valid":              d["schema_locked"],
                # Additional fields the existing eval pipeline reads.
                "truth":                     truth,
                "prediction":                d["prediction"],
                "schema_locked":             d["schema_locked"],
                "violations":                d["violations"],
                "latency_ms":                d["latency_ms"],
                "n_in_tokens":               d["n_in_tokens"],
                "n_out_tokens":              d["n_out_tokens"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if d["schema_locked"]:
                locked += 1
            if i % log_every == 0 or i == n:
                print(f"  [{i}/{n}] schema_locked={locked}/{i} ({100.0*locked/i:.1f}%)",
                      file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-dev", default="data/processed/dev.jsonl")
    p.add_argument("--source-test", default="data/processed/test.jsonl")
    p.add_argument("--source-runtime",
                   default="data/processed/runtime_round0/phase1-closure-baseline-v1/runtime_rows_all.jsonl")
    p.add_argument("--out-dir", default="artifacts/reports/base")
    p.add_argument("--model-path", default="base/qwen35_08b/hf_cache_link")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0,
                   help="If >0, only decode the first N rows from each source (smoke / dev runs).")
    p.add_argument("--only", choices=["dev", "test", "runtime", "all"], default="all")
    args = p.parse_args(argv)

    print(f"Loading model from {args.model_path} ...", file=sys.stderr)
    hf_decoder.load(args.model_path)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "dev":     (args.source_dev,     out_dir / "base_dev_predictions.jsonl"),
        "test":    (args.source_test,    out_dir / "base_test_predictions.jsonl"),
        "runtime": (args.source_runtime, out_dir / "base_runtime_replay_predictions.jsonl"),
    }
    targets = list(sources) if args.only == "all" else [args.only]
    for name in targets:
        src_path, out_path = sources[name]
        rows = _load_jsonl(Path(src_path))
        if args.limit > 0:
            rows = rows[: args.limit]
        print(f"\n=== {name}: {len(rows)} rows -> {out_path} ===", file=sys.stderr)
        _run_source(rows, out_path,
                    with_examples=True, max_new_tokens=args.max_new_tokens)
    print("done.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

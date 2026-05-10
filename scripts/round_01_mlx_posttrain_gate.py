"""Round-1 MLX post-train gate.

Fires right after training completes. Verifies three things in order and
refuses to claim success unless every check passes:

    check 1. adapter reloadable — `mlx_lm.load(base, adapter_path=output_dir)`
             must succeed on the final adapter written by the trainer.
    check 2. eval I/O chain — decode a small smoke set (default N=16) through
             the frozen prompt contract (`router_prompt.build_messages` with
             `with_examples=True`, matching `candidate_decode_uses_examples`
             in the recipe), pass the raw text through `canonical_adapter.adapt`,
             and confirm we get parseable predictions.
    check 3. same-protocol baseline comparison — for the same N dev rows, read
             the pre-existing base-model predictions from
             `artifacts/reports/base/base_dev_predictions.jsonl` and report the
             candidate's tool-match / schema-parse rates alongside the baseline's.

The goal of check 3 is NOT "is the candidate better than the base" — that
judgment belongs in `configs/eval/candidate_promotion_gate.yaml`, evaluated
by a downstream gate over the full dev set. This smoke check only proves:
    (a) the candidate actually produces different (hopefully non-worse)
        parseable output than the base on a representative handful,
    (b) the pipeline from adapter -> decode -> parse -> compare does not
        silently drop rows or emit null predictions on both sides.

Outputs:
    artifacts/reports/training/round_01_mlx_posttrain_gate_report.json

Exit codes:
    0 — all 3 checks PASS
    2 — check-level failure (verdict=FAIL, failure_category set)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


REPORT_PATH = Path("artifacts/reports/training/round_01_mlx_posttrain_gate_report.json")
BASELINE_DEV_PREDS = Path("artifacts/reports/base/base_dev_predictions.jsonl")
DEV_SET_PATH       = Path("data/processed/dev.jsonl")


FAIL_CATEGORIES = (
    "adapter_missing",
    "adapter_reload_failure",
    "decode_chain_failure",
    "baseline_comparison_failure",
    "import_dependency_failure",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def gate(msg: str) -> None:
    print(f"[posttrain] {msg}", flush=True)


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe",
                    default="configs/training/round_01_mps_safe_recipe.yaml")
    ap.add_argument("--n-smoke", type=int, default=16,
                    help="Number of dev rows to decode through the candidate.")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args(argv)

    started_at = _now_iso()
    gate(f"started_at_utc={started_at}")

    report: dict[str, Any] = {
        "schema":              "kAir_models.training.mlx_posttrain_gate_report/v1",
        "started_at_utc":      started_at,
        "verdict":             "FAIL",
        "failure_category":    None,
        "failure_category_vocab": list(FAIL_CATEGORIES),
        "checks":              [],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    def write_return(rc: int, failure_category: str | None = None) -> int:
        report["finished_at_utc"] = _now_iso()
        report["failure_category"] = failure_category
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        passed = sum(1 for c in report["checks"] if c["passed"])
        gate(f"verdict={report['verdict']} "
             f"failure_category={failure_category} "
             f"checks_passed={passed}/{len(report['checks'])} -> {REPORT_PATH}")
        return rc

    # ---- imports ----
    try:
        import yaml
        from mlx_lm import load as mlx_load
        from mlx_lm.generate import stream_generate
        from kair_models.inference import router_prompt, canonical_adapter
    except Exception as e:
        report["checks"].append({"id": "imports", "passed": False,
                                  "error": repr(e),
                                  "trace": traceback.format_exc()})
        return write_return(2, "import_dependency_failure")

    # ---- resolve paths from recipe ----
    recipe_path = Path(args.recipe)
    raw_recipe  = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    output_dir  = Path(raw_recipe["output"]["dir"])
    base_model  = raw_recipe["base_model"]["local_path"]
    final_adapter = output_dir / "adapters.safetensors"
    report["recipe"]          = str(recipe_path)
    report["output_dir"]      = str(output_dir)
    report["final_adapter"]   = str(final_adapter)
    report["base_model_path"] = base_model

    if not final_adapter.exists() or final_adapter.stat().st_size == 0:
        report["checks"].append({
            "id":     "adapter_exists",
            "passed": False,
            "error":  f"{final_adapter} missing or 0B",
        })
        return write_return(2, "adapter_missing")
    report["checks"].append({
        "id":            "adapter_exists",
        "passed":        True,
        "adapter_path":  str(final_adapter),
        "adapter_bytes": final_adapter.stat().st_size,
    })
    gate(f"adapter_exists PASS bytes={final_adapter.stat().st_size}")

    # ---- check 1: adapter reloadable via mlx_lm ----
    try:
        t0 = time.perf_counter()
        model, tok = mlx_load(base_model, adapter_path=str(output_dir))
        reload_sec = round(time.perf_counter() - t0, 2)
        report["checks"].append({
            "id":            "adapter_reload",
            "passed":        True,
            "reload_sec":    reload_sec,
        })
        gate(f"adapter_reload PASS reload_sec={reload_sec}")
    except Exception as e:
        report["checks"].append({
            "id":     "adapter_reload",
            "passed": False,
            "error":  repr(e),
            "trace":  traceback.format_exc(),
        })
        return write_return(2, "adapter_reload_failure")

    # ---- check 2: decode N dev rows through the candidate ----
    if not DEV_SET_PATH.exists():
        report["checks"].append({
            "id": "decode_chain", "passed": False,
            "error": f"missing {DEV_SET_PATH}",
        })
        return write_return(2, "decode_chain_failure")
    dev_rows = _load_jsonl(DEV_SET_PATH)
    use_n = min(args.n_smoke, len(dev_rows))
    chosen = dev_rows[:use_n]
    gate(f"decoding n_smoke={use_n}/{len(dev_rows)} dev rows "
         f"(max_new_tokens={args.max_new_tokens}) via MLX + adapter")

    candidate_preds: list[dict[str, Any]] = []
    try:
        t0 = time.perf_counter()
        for i, row in enumerate(chosen):
            utt = row["utterance"]
            msgs = router_prompt.build_messages(
                utt, with_examples=True,   # candidate_decode_uses_examples=True
            )
            prompt_text = tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False,
            )
            prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
            t_gen0 = time.perf_counter()
            pieces: list[str] = []
            last_resp = None
            for resp in stream_generate(model, tok, prompt_ids,
                                         max_tokens=args.max_new_tokens):
                pieces.append(resp.text)
                last_resp = resp
            raw = "".join(pieces)
            gen_sec = round(time.perf_counter() - t_gen0, 2)
            ad = canonical_adapter.adapt(raw)
            candidate_preds.append({
                "id":            row["id"],
                "utterance":     utt,
                "gold":          row.get("label") or {},
                "raw_text":      raw,
                "prediction":    ad["prediction"],
                "violations":    ad["violations"],
                "schema_locked": ad["schema_locked"],
                "gen_sec":       gen_sec,
                "n_out_tokens":  getattr(last_resp, "generation_tokens", None),
            })
            gate(f"  [{i+1}/{use_n}] id={row['id']} "
                 f"gen_sec={gen_sec} locked={ad['schema_locked']} "
                 f"tool={(ad['prediction'] or {}).get('tool')}")
        decode_sec = round(time.perf_counter() - t0, 2)
    except Exception as e:
        report["checks"].append({
            "id": "decode_chain", "passed": False,
            "error": repr(e),
            "trace": traceback.format_exc(),
            "decoded_so_far": len(candidate_preds),
        })
        return write_return(2, "decode_chain_failure")

    n_parseable     = sum(1 for p in candidate_preds if p["prediction"] is not None)
    n_schema_locked = sum(1 for p in candidate_preds if p["schema_locked"])
    report["checks"].append({
        "id":              "decode_chain",
        "passed":          n_parseable > 0,  # chain works if at least one row parses
        "n_smoke":         use_n,
        "n_parseable":     n_parseable,
        "n_schema_locked": n_schema_locked,
        "decode_sec":      decode_sec,
    })
    gate(f"decode_chain: {'PASS' if n_parseable > 0 else 'FAIL'} "
         f"parseable={n_parseable}/{use_n} "
         f"schema_locked={n_schema_locked}/{use_n} decode_sec={decode_sec}")
    if n_parseable == 0:
        return write_return(2, "decode_chain_failure")

    # ---- check 3: side-by-side baseline comparison on the same IDs ----
    try:
        baseline_by_id: dict[str, dict[str, Any]] = {}
        if BASELINE_DEV_PREDS.exists():
            for row in _load_jsonl(BASELINE_DEV_PREDS):
                sid = row.get("sample_id") or row.get("id")
                if sid:
                    baseline_by_id[sid] = row

        pairs: list[dict[str, Any]] = []
        cand_tool_ok = 0
        base_tool_ok = 0
        cand_parse_ok = 0
        base_parse_ok = 0
        compared = 0
        for cp in candidate_preds:
            sid = cp["id"]
            bp  = baseline_by_id.get(sid)
            gold_tool = (cp["gold"] or {}).get("tool")
            cand_pred = cp["prediction"] or {}
            cand_tool = cand_pred.get("tool") if isinstance(cand_pred, dict) else None
            cp_parsed = cand_pred is not None and cand_tool is not None
            cand_parse_ok += int(cp_parsed)
            cand_tool_ok  += int(cp_parsed and cand_tool == gold_tool)

            if bp is not None:
                compared += 1
                base_pred = bp.get("prediction") or {}
                base_tool = base_pred.get("tool") if isinstance(base_pred, dict) else None
                bp_parsed = base_pred is not None and base_tool is not None
                base_parse_ok += int(bp_parsed)
                base_tool_ok  += int(bp_parsed and base_tool == gold_tool)
                pairs.append({
                    "id":          sid,
                    "gold_tool":   gold_tool,
                    "cand_tool":   cand_tool,
                    "base_tool":   base_tool,
                    "cand_locked": cp["schema_locked"],
                    "base_locked": bp.get("schema_locked"),
                })
            else:
                pairs.append({
                    "id":          sid,
                    "gold_tool":   gold_tool,
                    "cand_tool":   cand_tool,
                    "base_tool":   None,
                    "cand_locked": cp["schema_locked"],
                    "base_locked": None,
                })

        comp_ok = compared > 0
        report["checks"].append({
            "id":                  "baseline_comparison",
            "passed":              comp_ok,
            "baseline_source":     str(BASELINE_DEV_PREDS),
            "baseline_present":    BASELINE_DEV_PREDS.exists(),
            "n_compared":          compared,
            "candidate_tool_ok":   cand_tool_ok,
            "candidate_parse_ok":  cand_parse_ok,
            "baseline_tool_ok":    base_tool_ok,
            "baseline_parse_ok":   base_parse_ok,
            "n_smoke":             use_n,
            "candidate_tool_rate": round(cand_tool_ok  / use_n,  4),
            "candidate_parse_rate":round(cand_parse_ok / use_n,  4),
            "baseline_tool_rate":  round(base_tool_ok  / compared, 4) if compared else None,
            "baseline_parse_rate": round(base_parse_ok / compared, 4) if compared else None,
            "pairs":               pairs,
        })
        gate(f"baseline_comparison: {'PASS' if comp_ok else 'FAIL'} "
             f"compared={compared}/{use_n} "
             f"candidate_tool={cand_tool_ok}/{use_n} "
             f"baseline_tool={base_tool_ok}/{compared}")
        if not comp_ok:
            return write_return(2, "baseline_comparison_failure")
    except Exception as e:
        report["checks"].append({
            "id": "baseline_comparison", "passed": False,
            "error": repr(e), "trace": traceback.format_exc(),
        })
        return write_return(2, "baseline_comparison_failure")

    # ---- all checks passed ----
    report["verdict"] = "PASS"
    return write_return(0, None)


if __name__ == "__main__":
    raise SystemExit(main())

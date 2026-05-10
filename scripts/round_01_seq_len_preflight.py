"""Round-1 pre-training seq-len preflight.

Standalone gate that refuses to start Round 1 training when the current recipe's
`max_seq_len` would drop every (or even a material share) of rows at the
`row_to_chat_tokens` boundary. This is the fix for the 2026-04-20 incident
where safe-recipe `max_seq_len=512` silently produced zero usable rows (all
prompts were ≥1040 tokens), manifesting downstream as a dataset-build failure
after model+LoRA had already loaded.

Outputs (in this order of importance):

    1. retained_rate (float in [0,1]) — frac of rows where
       `len(prompt_only) < max_seq_len`. Computed over every row in every
       manifest listed under `data_mixture` in the recipe.
    2. per-source and overall stats: prompt_len min / p50 / p95 / max and
       full_len min / p50 / p95 / max.
    3. retained / dropped counts (overall and per source).
    4. verdict: PASS iff retained_rate > 0; FAIL with exit 2 otherwise.

This is intentionally CPU-only (tokenizer only — no model load). It must be
safe to run before any GPU is touched, so it can gate whether the Metal /
MPS path is even attempted.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPORT_PATH = Path("artifacts/reports/training/round_01_seq_len_preflight_report.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _pctile(xs: list[int], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round((len(s) - 1) * q))))
    return float(s[k])


def _stat(lens: list[int]) -> dict[str, float]:
    if not lens:
        return {"n": 0, "min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
    return {
        "n":    len(lens),
        "min":  int(min(lens)),
        "p50":  _pctile(lens, 0.50),
        "p95":  _pctile(lens, 0.95),
        "max":  int(max(lens)),
        "mean": round(statistics.mean(lens), 2),
    }


def _load_recipe(recipe_path: Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(recipe_path.read_text(encoding="utf-8"))


def _load_tokenizer(base_model_path: str):
    # Use HF tokenizer directly — do not import mlx_lm here so this gate
    # doesn't even touch Metal. The router_prompt builder is framework-
    # agnostic and only needs a chat-template-capable tokenizer.
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(base_model_path, use_fast=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe",
                    default="configs/training/round_01_mps_safe_recipe.yaml")
    ap.add_argument("--max-rows-per-source", type=int, default=0,
                    help="0 means scan every row. Use a small value (e.g. 200) for a sanity run.")
    args = ap.parse_args(argv)

    from kair_models.inference import router_prompt
    from kair_models.training.pack_data import load_manifest, iter_rows_from_manifest

    started = _now_iso()
    recipe = _load_recipe(Path(args.recipe))
    base_path = recipe["base_model"]["local_path"]
    max_seq_len = int(recipe["training"]["max_seq_len"])
    data_mixture = recipe["data_mixture"]

    print(f"[preflight] started_at_utc={started}", flush=True)
    print(f"[preflight] recipe={args.recipe}", flush=True)
    print(f"[preflight] max_seq_len={max_seq_len}", flush=True)
    print(f"[preflight] n_sources={len(data_mixture)}", flush=True)

    tok = _load_tokenizer(base_path)

    per_source: list[dict[str, Any]] = []
    all_prompt_lens: list[int] = []
    all_full_lens: list[int] = []
    total_seen = 0
    total_retained = 0
    total_dropped_prompt_too_long = 0
    total_dropped_no_utterance_or_label = 0

    for src in data_mixture:
        src_id = src["source_id"]
        manifest_path = Path(src["manifest"])
        print(f"[preflight] --- source={src_id} manifest={manifest_path} ---", flush=True)
        m = load_manifest(manifest_path.parent)

        prompt_lens: list[int] = []
        full_lens:   list[int] = []
        seen = retained = dropped_prompt = dropped_missing = 0

        for row in iter_rows_from_manifest(m):
            if args.max_rows_per_source and seen >= args.max_rows_per_source:
                break
            seen += 1
            utterance = row.get("utterance") or row.get("input")
            label = row.get("label") or row.get("target")
            if not utterance or label is None:
                dropped_missing += 1
                continue
            prompt_msgs = router_prompt.build_messages(utterance, with_examples=False)
            full_msgs = list(prompt_msgs) + [{
                "role": "assistant",
                "content": json.dumps(label, ensure_ascii=False),
            }]
            # apply_chat_template's return shape varies between transformers
            # minor versions: an int-list, a nested [[ids]], or a BatchEncoding.
            # Normalize to a flat list-of-ints via the text path: render the
            # chat template as a string, then encode with add_special_tokens
            # off (the template already inserts <|im_start|>, <|im_end|>, etc).
            prompt_text = tok.apply_chat_template(
                prompt_msgs, add_generation_prompt=True, tokenize=False,
            )
            full_text   = tok.apply_chat_template(full_msgs, tokenize=False)
            prompt_only = tok.encode(prompt_text, add_special_tokens=False)
            full_tokens = tok.encode(full_text,   add_special_tokens=False)
            prompt_lens.append(len(prompt_only))
            full_lens.append(len(full_tokens))
            if len(prompt_only) < max_seq_len:
                retained += 1
            else:
                dropped_prompt += 1

        per_source.append({
            "source_id":                    src_id,
            "manifest":                     str(manifest_path),
            "seen":                         seen,
            "retained":                     retained,
            "dropped_prompt_too_long":      dropped_prompt,
            "dropped_missing_fields":       dropped_missing,
            "retained_rate":                round(retained / seen, 4) if seen else 0.0,
            "prompt_len_stats":             _stat(prompt_lens),
            "full_len_stats":               _stat(full_lens),
        })
        print(
            f"[preflight] {src_id}: seen={seen} retained={retained} "
            f"dropped_prompt={dropped_prompt} dropped_missing={dropped_missing} "
            f"retained_rate={retained/seen if seen else 0:.4f}",
            flush=True,
        )
        print(
            f"[preflight] {src_id} prompt_len min={min(prompt_lens) if prompt_lens else 0} "
            f"p50={_pctile(prompt_lens,0.5):.0f} p95={_pctile(prompt_lens,0.95):.0f} "
            f"max={max(prompt_lens) if prompt_lens else 0}",
            flush=True,
        )
        print(
            f"[preflight] {src_id} full_len   min={min(full_lens) if full_lens else 0} "
            f"p50={_pctile(full_lens,0.5):.0f} p95={_pctile(full_lens,0.95):.0f} "
            f"max={max(full_lens) if full_lens else 0}",
            flush=True,
        )

        all_prompt_lens.extend(prompt_lens)
        all_full_lens.extend(full_lens)
        total_seen     += seen
        total_retained += retained
        total_dropped_prompt_too_long      += dropped_prompt
        total_dropped_no_utterance_or_label += dropped_missing

    overall_rate = round(total_retained / total_seen, 4) if total_seen else 0.0
    verdict = "PASS" if total_retained > 0 else "FAIL"

    report = {
        "schema":                       "kAir_models.training.seq_len_preflight_report/v1",
        "started_at_utc":               started,
        "finished_at_utc":              _now_iso(),
        "recipe":                       args.recipe,
        "recipe_max_seq_len":           max_seq_len,
        "verdict":                      verdict,
        "overall": {
            "seen":                         total_seen,
            "retained":                     total_retained,
            "dropped_prompt_too_long":      total_dropped_prompt_too_long,
            "dropped_missing_fields":       total_dropped_no_utterance_or_label,
            "retained_rate":                overall_rate,
            "prompt_len_stats":             _stat(all_prompt_lens),
            "full_len_stats":               _stat(all_full_lens),
        },
        "per_source":                   per_source,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[preflight] report -> {REPORT_PATH}", flush=True)
    print(
        f"[preflight] OVERALL seen={total_seen} retained={total_retained} "
        f"dropped_prompt={total_dropped_prompt_too_long} "
        f"dropped_missing={total_dropped_no_utterance_or_label} "
        f"retained_rate={overall_rate:.4f} verdict={verdict}",
        flush=True,
    )

    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

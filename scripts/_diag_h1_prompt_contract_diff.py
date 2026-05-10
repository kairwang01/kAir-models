"""Directive-I Diagnostic H1: train vs eval prompt contract byte-level diff.

Produces two artifacts:
    artifacts/reports/training/round_01_diag_H1_prompt_contract_diff.md
    artifacts/reports/training/round_01_diag_H1_prompt_contract_diff.json

For 3 dev rows (1 hardcase, 1 mixed, 1 easy), it reconstructs:
    A. TRAIN string  = apply_chat_template(build_messages(utt, with_examples=False) + [assistant(label)])
       TRAIN prefix  = apply_chat_template(build_messages(utt, with_examples=False), add_generation_prompt=True)
    B. EVAL string   = apply_chat_template(build_messages(utt, with_examples=True ), add_generation_prompt=True)

    The trainer uses the TRAIN prefix as the "prompt" portion (for prompt_offset
    masking); the posttrain gate feeds the EVAL string as the prompt to
    stream_generate. So those two strings — TRAIN prefix vs EVAL — are what
    the model sees as "context before it starts speaking" at the two phases.

Outputs:
    - byte / token identical? yes|no
    - first differing byte offset
    - structural chunk breakdown: system prefix, examples block, final user turn,
      assistant start delimiter
    - excerpts around first diff
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path

from kair_models.inference import router_prompt
from mlx_lm import load as mlx_load


RECIPE_BASE = "/Users/kair/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
DEV_PATH = Path("data/processed/dev.jsonl")
OUT_JSON = Path("artifacts/reports/training/round_01_diag_H1_prompt_contract_diff.json")
OUT_MD   = Path("artifacts/reports/training/round_01_diag_H1_prompt_contract_diff.md")


def pick_rows() -> list[dict]:
    """Pick 3 rows: 1 hardcase, 1 mixed, 1 easy."""
    rows = [json.loads(l) for l in DEV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    picks = []
    seen_buckets = set()
    for r in rows:
        rid = r.get("id", "")
        for prefix in ("hardcases_", "mixed_", "easy_"):
            if rid.startswith(prefix) and prefix not in seen_buckets:
                picks.append(r)
                seen_buckets.add(prefix)
                break
        if len(seen_buckets) == 3:
            break
    return picks


def render(tok, utt: str, label: dict, *, with_examples: bool, full: bool):
    """Render a prompt string via the tokenizer's chat template.

    If full=True  : prompt + assistant(label) (training full string).
    If full=False : prompt only with add_generation_prompt=True (eval prefix).
    """
    prompt_msgs = router_prompt.build_messages(utt, with_examples=with_examples)
    if full:
        msgs = list(prompt_msgs) + [
            {"role": "assistant",
             "content": json.dumps(label, ensure_ascii=False)}
        ]
        s = tok.apply_chat_template(msgs, tokenize=False)
    else:
        s = tok.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=False
        )
    # Also tokenize to get id lengths for H2 context.
    ids = tok.encode(s, add_special_tokens=False)
    return s, ids


def first_diff_byte(a: str, b: str) -> int:
    """Return first differing byte offset, or -1 if identical."""
    ab, bb = a.encode("utf-8"), b.encode("utf-8")
    n = min(len(ab), len(bb))
    for i in range(n):
        if ab[i] != bb[i]:
            return i
    if len(ab) != len(bb):
        return n
    return -1


def excerpt_around(s: str, off: int, radius: int = 120) -> str:
    b = s.encode("utf-8")
    a = max(0, off - radius)
    z = min(len(b), off + radius)
    try:
        return b[a:z].decode("utf-8", errors="replace")
    except Exception:
        return "<decode-err>"


def structural_probe(train_prefix: str, eval_prefix: str) -> dict:
    """Probe for common structural elements — raw substring presence.

    We look for evidence of the 6 few-shot user utterances and the JSON payloads
    that encode the assistant demos. We also look for the qwen chat delimiters.
    """
    qwen_markers = [
        "<|im_start|>system",
        "<|im_start|>user",
        "<|im_start|>assistant",
        "<|im_end|>",
    ]
    # Distinctive literal strings from each few-shot example.
    few_shot_markers = [
        "Play some lo-fi for studying",
        "Tell John I'll be 10 min late",
        "send a text",
        "how big is the moon",
        "用公交回去",
        "thanks!",
    ]

    def counts(s: str, markers: list[str]) -> dict:
        return {m: s.count(m) for m in markers}

    return {
        "train_qwen_delim_counts": counts(train_prefix, qwen_markers),
        "eval_qwen_delim_counts":  counts(eval_prefix,  qwen_markers),
        "train_fewshot_marker_counts": counts(train_prefix, few_shot_markers),
        "eval_fewshot_marker_counts":  counts(eval_prefix,  few_shot_markers),
        "train_char_len": len(train_prefix),
        "eval_char_len":  len(eval_prefix),
    }


def main():
    print("[h1] loading tokenizer via mlx_lm.load (weights unused for diff)...", flush=True)
    _model, tok = mlx_load(RECIPE_BASE)
    print("[h1] tokenizer loaded", flush=True)

    rows = pick_rows()
    print(f"[h1] picked {len(rows)} dev rows: {[r['id'] for r in rows]}", flush=True)

    samples = []
    for row in rows:
        utt   = row["utterance"]
        label = row.get("label") or {}
        rid   = row["id"]

        train_full, train_full_ids = render(tok, utt, label, with_examples=False, full=True)
        train_pre,  train_pre_ids  = render(tok, utt, label, with_examples=False, full=False)
        eval_pre,   eval_pre_ids   = render(tok, utt, label, with_examples=True,  full=False)

        diff_off = first_diff_byte(train_pre, eval_pre)
        identical = (diff_off < 0)

        struct = structural_probe(train_pre, eval_pre)

        udiff = list(difflib.unified_diff(
            train_pre.splitlines(keepends=True),
            eval_pre.splitlines(keepends=True),
            fromfile=f"{rid}.TRAIN_prefix",
            tofile=f"{rid}.EVAL_prefix",
            n=1,
        ))

        samples.append({
            "id": rid,
            "utterance": utt,
            "gold_tool": label.get("tool"),
            "train_full_char_len": len(train_full),
            "train_full_token_len": len(train_full_ids),
            "train_prefix_char_len": len(train_pre),
            "train_prefix_token_len": len(train_pre_ids),
            "eval_prefix_char_len": len(eval_pre),
            "eval_prefix_token_len": len(eval_pre_ids),
            "prompts_identical": identical,
            "first_diff_byte_offset": diff_off,
            "excerpt_train_around_diff": excerpt_around(train_pre, max(0, diff_off)),
            "excerpt_eval_around_diff":  excerpt_around(eval_pre,  max(0, diff_off)),
            "structural_probe": struct,
            "unified_diff_head_60_lines": "".join(udiff[:60]),
        })

    report = {
        "schema": "kAir_models.training.diag_h1_prompt_contract_diff/v1",
        "recipe": "configs/training/round_01_mps_safe_recipe.yaml",
        "train_builder_call":  "build_messages(utterance, with_examples=False)",
        "eval_builder_call":   "build_messages(utterance, with_examples=True )",
        "recipe_prompt_contract": {
            "builder_function_declared": "build_messages(utterance, with_examples=False)",
            "baseline_decode_uses_examples":  True,
            "candidate_decode_uses_examples": True,
        },
        "train_code_reference":
            "src/kair_models/training/lora_round_mlx.py:157 (prompt_msgs = router_prompt.build_messages(utterance, with_examples=False))",
        "eval_code_reference":
            "scripts/round_01_mlx_posttrain_gate.py:184-186 (router_prompt.build_messages(utt, with_examples=True))",
        "samples": samples,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[h1] wrote {OUT_JSON}", flush=True)

    # Also write a human-readable markdown report.
    md = []
    md.append("# Diagnostic H1 — Train vs Eval Prompt Contract Diff\n")
    md.append("**Recipe:** `configs/training/round_01_mps_safe_recipe.yaml`\n")
    md.append("**Train builder call:** `build_messages(utterance, with_examples=False)` "
              "(src/kair_models/training/lora_round_mlx.py:157)\n")
    md.append("**Eval builder call:**  `build_messages(utterance, with_examples=True)`  "
              "(scripts/round_01_mlx_posttrain_gate.py:184-186)\n")
    md.append("**Recipe declaration:** `prompt_contract.candidate_decode_uses_examples: true` (recipe line 90)\n\n")

    md.append("## Summary\n")
    ident_count = sum(1 for s in samples if s["prompts_identical"])
    md.append(f"- Samples compared: **{len(samples)}**\n")
    md.append(f"- Train prefix == Eval prefix (byte-identical): **{ident_count}/{len(samples)}**\n")
    md.append("- Conclusion: **train prompt != eval prompt** — the model was fine-tuned on "
              "SYSTEM+USER-only prompts but is evaluated with SYSTEM+(6 few-shot pairs)+USER prompts. "
              "The `with_examples` flag flips between the two phases.\n\n")

    md.append("## Per-sample byte-level diff\n\n")
    for s in samples:
        md.append(f"### `{s['id']}` — {s['gold_tool']}\n")
        md.append(f"- utterance: `{s['utterance']}`\n")
        md.append(f"- train_prefix: `{s['train_prefix_token_len']}` tokens / "
                  f"`{s['train_prefix_char_len']}` chars\n")
        md.append(f"- eval_prefix:  `{s['eval_prefix_token_len']}` tokens / "
                  f"`{s['eval_prefix_char_len']}` chars\n")
        md.append(f"- prompts_identical: **{s['prompts_identical']}**\n")
        md.append(f"- first_diff_byte_offset: **{s['first_diff_byte_offset']}**\n")
        sp = s["structural_probe"]
        md.append("- qwen delim counts — train: "
                  f"`{sp['train_qwen_delim_counts']}` | eval: "
                  f"`{sp['eval_qwen_delim_counts']}`\n")
        md.append("- few-shot marker counts — train: "
                  f"`{sp['train_fewshot_marker_counts']}` | eval: "
                  f"`{sp['eval_fewshot_marker_counts']}`\n\n")
        md.append("**Excerpt around first diff (train):**\n\n")
        md.append("```\n" + s["excerpt_train_around_diff"] + "\n```\n\n")
        md.append("**Excerpt around first diff (eval):**\n\n")
        md.append("```\n" + s["excerpt_eval_around_diff"] + "\n```\n\n")
        md.append("**Unified diff (head 60 lines):**\n\n")
        md.append("```diff\n" + s["unified_diff_head_60_lines"] + "\n```\n\n")

    OUT_MD.write_text("".join(md), encoding="utf-8")
    print(f"[h1] wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()

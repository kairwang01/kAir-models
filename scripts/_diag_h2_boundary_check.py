"""Directive-I Diagnostic H2: prompt_offset / boundary / delimiter alignment.

Questions answered:
    Q1. Does prompt_offset used by the trainer land exactly at the assistant
        content start in the FULL token sequence? i.e. is
            full_tokens[:prompt_offset] == prompt_only_tokens ?
    Q2. Does the chat template inject `<think>...</think>` or a similar hidden
        block when `add_generation_prompt=True`? Is that block in the TRAIN
        prefix but NOT in the TRAIN FULL, and therefore NOT learned?
    Q3. Is the delimiter preceding the actual assistant content consistent
        between TRAIN FULL (where loss is computed on assistant tokens) and
        EVAL PREFIX (where the model must continue from a generation prompt)?

Outputs:
    artifacts/reports/training/round_01_diag_H2_boundary_check.json
    artifacts/reports/training/round_01_diag_H2_boundary_check.md
"""
from __future__ import annotations

import json
from pathlib import Path

from kair_models.inference import router_prompt
from mlx_lm import load as mlx_load


BASE_PATH = "/Users/kair/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
DEV_PATH = Path("data/processed/dev.jsonl")
OUT_JSON = Path("artifacts/reports/training/round_01_diag_H2_boundary_check.json")
OUT_MD   = Path("artifacts/reports/training/round_01_diag_H2_boundary_check.md")


def pick_rows() -> list[dict]:
    rows = [json.loads(l) for l in DEV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    picks = []
    seen = set()
    for r in rows:
        rid = r.get("id", "")
        for prefix in ("hardcases_", "mixed_", "easy_"):
            if rid.startswith(prefix) and prefix not in seen:
                picks.append(r)
                seen.add(prefix)
                break
        if len(seen) == 3:
            break
    return picks


def decode_id_list(tok, ids: list[int]) -> str:
    # Use tok.decode; keep special tokens visible as literal text if possible.
    try:
        return tok.decode(ids)
    except Exception:
        # fall back to per-token decode
        return "".join(tok.decode([i]) for i in ids)


def main():
    print("[h2] loading tokenizer...", flush=True)
    _model, tok = mlx_load(BASE_PATH)
    print("[h2] tokenizer loaded", flush=True)

    rows = pick_rows()
    print(f"[h2] picked {len(rows)} rows: {[r['id'] for r in rows]}", flush=True)

    results = []
    for row in rows:
        utt = row["utterance"]
        label = row.get("label") or {}
        rid = row["id"]

        prompt_msgs = router_prompt.build_messages(utt, with_examples=False)
        full_msgs = list(prompt_msgs) + [
            {"role": "assistant",
             "content": json.dumps(label, ensure_ascii=False)}
        ]

        # Exact strings the trainer uses (per lora_round_mlx.py:157-165)
        full_tokens  = tok.apply_chat_template(full_msgs,   return_dict=False)
        prompt_only  = tok.apply_chat_template(prompt_msgs,
                                                add_generation_prompt=True,
                                                return_dict=False)

        # Eval-time prefix (what posttrain gate feeds stream_generate)
        eval_msgs = router_prompt.build_messages(utt, with_examples=True)
        eval_pre_tok = tok.apply_chat_template(eval_msgs,
                                                add_generation_prompt=True,
                                                return_dict=False)

        # Q1: does prompt_only == full_tokens[:prompt_offset]?
        prompt_offset = len(prompt_only)
        prefix_match = (full_tokens[:prompt_offset] == list(prompt_only))

        # Q2: does the chat template inject <think> on generation_prompt?
        prompt_tail_ids = prompt_only[-16:]
        prompt_tail_str = decode_id_list(tok, prompt_tail_ids)

        # What comes right AFTER prompt_offset in full_tokens (i.e. the start
        # of the loss window)?
        after_offset_ids = full_tokens[prompt_offset:prompt_offset + 16]
        after_offset_str = decode_id_list(tok, after_offset_ids)

        # Where is <|im_start|>assistant in full_tokens?
        full_str = tok.apply_chat_template(full_msgs, tokenize=False)
        assistant_marker = "<|im_start|>assistant"
        marker_pos_in_full_str = full_str.rfind(assistant_marker)

        # Q3: delimiter consistency train vs eval
        # Get the LAST 16 tokens of the eval prefix to compare.
        eval_tail_ids = eval_pre_tok[-16:]
        eval_tail_str = decode_id_list(tok, eval_tail_ids)

        # Does prompt_only tail include <think>?
        prompt_has_think = "<think>" in prompt_tail_str
        full_has_think   = "<think>" in full_str
        eval_has_think   = "<think>" in eval_tail_str

        # Count tokens between prompt_offset and end of full — those are the
        # tokens the trainer will compute loss on (the "assistant + <|im_end|>"
        # region).
        n_loss_tokens = len(full_tokens) - prompt_offset

        # Probe: reconstruct what the model is actually asked to predict first.
        # That is full_tokens[prompt_offset] — show its textual form.
        first_target_id = full_tokens[prompt_offset] if prompt_offset < len(full_tokens) else None
        first_target_str = decode_id_list(tok, [first_target_id]) if first_target_id is not None else None

        results.append({
            "id": rid,
            "utterance": utt,
            "gold_tool": label.get("tool"),
            "len_full_tokens": len(full_tokens),
            "len_prompt_only": prompt_offset,
            "prefix_match_full_begins_with_prompt": prefix_match,
            "n_loss_tokens": n_loss_tokens,
            "first_target_token_id": first_target_id,
            "first_target_token_str": first_target_str,
            "prompt_only_tail_decoded": prompt_tail_str,
            "full_after_offset_head_decoded": after_offset_str,
            "eval_prefix_tail_decoded": eval_tail_str,
            "train_prompt_has_think_tag": prompt_has_think,
            "train_full_has_think_tag":   full_has_think,
            "eval_prefix_has_think_tag":  eval_has_think,
            "assistant_marker_pos_in_full_str": marker_pos_in_full_str,
        })

    report = {
        "schema": "kAir_models.training.diag_h2_boundary_check/v1",
        "question_1":
            "Does full_tokens[:prompt_offset] == prompt_only? (mask alignment)",
        "question_2":
            "Does Qwen3 chat template inject <think> on add_generation_prompt?",
        "question_3":
            "Is the assistant-start delimiter consistent train-full vs eval-prefix?",
        "samples": results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[h2] wrote {OUT_JSON}", flush=True)

    # Write markdown
    md = []
    md.append("# Diagnostic H2 — Prompt Boundary / Delimiter / <think> Injection\n\n")
    md.append("## Questions\n")
    md.append("- **Q1** — Does `full_tokens[:prompt_offset] == prompt_only`? (Loss mask aligned to assistant content start?)\n")
    md.append("- **Q2** — Does the Qwen3 chat template inject `<think>` when `add_generation_prompt=True`? Is that block present in the train prefix but NOT in the train full?\n")
    md.append("- **Q3** — Is the delimiter at the assistant content boundary consistent between train-full (loss target) and eval-prefix (generate from)?\n\n")

    md.append("## Per-sample results\n\n")
    for s in results:
        md.append(f"### `{s['id']}` — {s['gold_tool']}\n")
        md.append(f"- len_full_tokens: `{s['len_full_tokens']}`\n")
        md.append(f"- len_prompt_only (== prompt_offset): `{s['len_prompt_only']}`\n")
        md.append(f"- **prefix_match_full_begins_with_prompt**: **{s['prefix_match_full_begins_with_prompt']}**\n")
        md.append(f"- n_loss_tokens (tokens the trainer computes loss on): `{s['n_loss_tokens']}`\n")
        md.append(f"- first_target_token: id=`{s['first_target_token_id']}` str=`{repr(s['first_target_token_str'])}`\n")
        md.append(f"- **train_prompt_only_tail (last 16 tokens decoded):** `{repr(s['prompt_only_tail_decoded'])}`\n")
        md.append(f"- **full_after_offset_head (first 16 tokens of loss region):** `{repr(s['full_after_offset_head_decoded'])}`\n")
        md.append(f"- **eval_prefix_tail (last 16 tokens, what model generates from at eval):** `{repr(s['eval_prefix_tail_decoded'])}`\n")
        md.append(f"- `<think>` tag presence — train_prompt: **{s['train_prompt_has_think_tag']}** | train_full: **{s['train_full_has_think_tag']}** | eval_prefix: **{s['eval_prefix_has_think_tag']}**\n\n")

    OUT_MD.write_text("".join(md), encoding="utf-8")
    print(f"[h2] wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()

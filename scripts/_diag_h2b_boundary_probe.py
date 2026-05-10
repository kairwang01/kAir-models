"""Directive-I Diagnostic H2b: drill into why prompt_only is NOT a prefix of full_tokens.

H2 showed `full_tokens[:prompt_offset] != prompt_only`. This probe tells us
WHERE the divergence happens and whether it's:
    (a) pure token-split drift (same text, different token ids at boundary), OR
    (b) genuine character/content divergence (template renders different text
        for generation_prompt mode vs past-assistant-turn mode).

If (a): loss is computed against a slightly-different tokenized boundary than
the one the model sees at generation time — minor but real train/eval drift.

If (b): the model is trained to predict "the next token after X" where X is a
different context than it will see at inference. This is a second contract
break on top of H1.
"""
from __future__ import annotations

import json
from pathlib import Path

from kair_models.inference import router_prompt
from mlx_lm import load as mlx_load


BASE_PATH = "/Users/kair/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
DEV_PATH = Path("data/processed/dev.jsonl")
OUT = Path("artifacts/reports/training/round_01_diag_H2b_boundary_probe.md")


def pick_rows(n=3):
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
        if len(seen) == n:
            break
    return picks


def main():
    _m, tok = mlx_load(BASE_PATH)
    rows = pick_rows()
    lines = []
    lines.append("# Diagnostic H2b — Token boundary probe\n\n")
    lines.append("For each sample we show:\n")
    lines.append("- last 10 tokens of `prompt_only` (prompt_only_tail)\n")
    lines.append("- tokens of `full_tokens[:prompt_offset]` around the first divergence\n")
    lines.append("- character decode of both tails to show what text each represents\n\n")
    for row in rows:
        utt = row["utterance"]
        label = row.get("label") or {}
        rid = row["id"]
        prompt_msgs = router_prompt.build_messages(utt, with_examples=False)
        full_msgs = list(prompt_msgs) + [
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)}
        ]
        full_tokens = tok.apply_chat_template(full_msgs, return_dict=False)
        prompt_only = tok.apply_chat_template(prompt_msgs,
                                               add_generation_prompt=True,
                                               return_dict=False)
        po = list(prompt_only)
        # find first differing position
        N = min(len(po), len(full_tokens))
        first_diff = -1
        for i in range(N):
            if full_tokens[i] != po[i]:
                first_diff = i
                break
        if first_diff < 0 and len(po) != len(full_tokens):
            first_diff = N

        # Show context around the first diff
        r = 8
        a, b = max(0, first_diff - r), min(len(po), first_diff + r)
        po_ids   = po[a:b]
        full_ids = full_tokens[a:min(len(full_tokens), first_diff + r)]

        def ids_strs(ids):
            return [(i, repr(tok.decode([i]))) for i in ids]

        lines.append(f"## `{rid}`\n")
        lines.append(f"- len(prompt_only)={len(po)}, len(full_tokens)={len(full_tokens)}\n")
        lines.append(f"- first_diff_token_idx: **{first_diff}**\n")
        if first_diff >= 0 and first_diff < len(po):
            lines.append(f"- prompt_only[{first_diff}]: `{ids_strs([po[first_diff]])}`\n")
        if first_diff >= 0 and first_diff < len(full_tokens):
            lines.append(f"- full_tokens[{first_diff}]: `{ids_strs([full_tokens[first_diff]])}`\n")
        lines.append(f"- prompt_only tokens [{a}:{b}] (ids, decoded):\n")
        for i, s in ids_strs(po_ids):
            lines.append(f"    - {i:>7d}  {s}\n")
        lines.append(f"- full_tokens tokens [{a}:{min(len(full_tokens), first_diff + r)}] (ids, decoded):\n")
        for i, s in ids_strs(full_ids):
            lines.append(f"    - {i:>7d}  {s}\n")
        # Decode to text
        lines.append(f"- prompt_only[{a}:].decoded: `{repr(tok.decode(po[a:]))}`\n")
        lines.append(f"- full_tokens[{a}:{len(po) + 5}].decoded: `{repr(tok.decode(full_tokens[a:len(po) + 5]))}`\n\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(lines), encoding="utf-8")
    print(f"[h2b] wrote {OUT}")


if __name__ == "__main__":
    main()

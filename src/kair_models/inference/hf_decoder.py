"""Thin HF-Transformers decoder for the local Qwen3.5-0.8B base.

Used by base_smoke_runner and base_baseline_predict. NOT used in production —
production runs through llama.cpp with the GBNF grammar. This is the path the
P1-baseline measurement requires (real model, no mock).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_MODEL = None
_TOK = None
_MODEL_PATH: str | None = None


def load(model_path: str = "base/qwen35_08b/hf_cache_link") -> None:
    """Load tokenizer + model lazily, exactly once. Local-only (no network)."""
    global _MODEL, _TOK, _MODEL_PATH
    if _MODEL is not None and _MODEL_PATH == model_path:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    p = Path(model_path)
    if not (p / "config.json").exists():
        raise FileNotFoundError(
            f"{model_path}/config.json not found. The base symlink should resolve "
            f"to an HF snapshot dir containing config.json (see manifests/qwen35_08b_base_path.txt)."
        )
    _TOK = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, device_map="auto"
    )
    _MODEL.eval()
    _MODEL_PATH = model_path


@dataclass
class DecodeResult:
    text: str
    latency_ms: int
    n_in_tokens: int
    n_out_tokens: int


_FROZEN_TOP_KEY_TOKENS = (
    '"tool"',
    '"args"',
    '"needs_clarification"',
    '"clarification_question"',
    '"confidence"',
    '"reason_code"',
)


class _BalancedBraceStop:
    """StoppingCriteria-compatible callable.

    FIX_C — only halt the moment the FIRST top-level {...} closes IF the emitted
    text additionally contains all 6 frozen top-level key tokens ("tool", "args",
    "needs_clarification", "clarification_question", "confidence", "reason_code").
    Otherwise keep generating up to max_new_tokens — gives the model a full window
    to emit every required meta key. As a loop guard (kAir-style runaway), also
    halts if a SECOND opening '{' appears at depth 0 (model started a fresh object
    before closing the first); the canonical adapter then brace-repairs the first.
    """
    def __init__(self, tokenizer, prompt_len: int):
        self.tok = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:  # type: ignore[no-untyped-def]
        new_ids = input_ids[0][self.prompt_len:]
        if new_ids.shape[0] < 2:
            return False
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        depth = 0
        in_str = False
        esc = False
        opened = False
        first_closed = False
        for ch in text:
            if in_str:
                if esc:        esc = False
                elif ch == "\\": esc = True
                elif ch == '"':  in_str = False
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                if first_closed:
                    # Loop guard — model began a fresh object; let adapter brace-repair.
                    return True
                if depth == 0 and opened:
                    # Same as above (defensive — should be caught by first_closed).
                    return True
                depth += 1; opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    first_closed = True
                    # Halt only when all 6 frozen top-level keys are visible in text.
                    if all(tok in text for tok in _FROZEN_TOP_KEY_TOKENS):
                        return True
        return False


def decode_chat(messages: list[dict[str, str]], *, max_new_tokens: int = 256,
                temperature: float = 0.0,
                stop_on_balanced_braces: bool = True) -> DecodeResult:
    """Render `messages` via the tokenizer's chat template, decode once, return assistant text.

    `stop_on_balanced_braces=True` halts generation as soon as one balanced top-level
    JSON object has been emitted. This is the right default for the router contract;
    set False only for diagnostic prompting.
    """
    if _MODEL is None or _TOK is None:
        load()
    import torch  # type: ignore
    from transformers import StoppingCriteriaList  # type: ignore

    prompt_text = _TOK.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    enc = _TOK(prompt_text, return_tensors="pt").to(_MODEL.device)  # type: ignore[union-attr]
    n_in = int(enc["input_ids"].shape[1])
    do_sample = temperature > 0.0
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": _TOK.eos_token_id,  # type: ignore[union-attr]
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
    if stop_on_balanced_braces:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [_BalancedBraceStop(_TOK, n_in)]
        )

    t0 = time.perf_counter()
    with torch.no_grad():
        out = _MODEL.generate(**enc, **gen_kwargs)  # type: ignore[union-attr]
    dt_ms = int((time.perf_counter() - t0) * 1000)

    new_ids = out[0][n_in:]
    text = _TOK.decode(new_ids, skip_special_tokens=True)  # type: ignore[union-attr]
    return DecodeResult(
        text=text.strip(), latency_ms=dt_ms,
        n_in_tokens=n_in, n_out_tokens=int(new_ids.shape[0]),
    )


__all__ = ["load", "decode_chat", "DecodeResult"]

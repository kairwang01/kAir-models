"""Frozen-contract router system prompt for the BASE Qwen3.5-0.8B (no fine-tune yet).

We hand the base model the contract verbatim. Anything the model still gets wrong
is a real measurement of the pre-train baseline — it is exactly what the LoRA
fine-tune is supposed to close.

This prompt is intentionally over-specified for the base path. After Round 1+
fine-tune, prompts will shrink to a thin role line + the user utterance.
"""
from __future__ import annotations

import json
from typing import Any

from kair_models.contracts import (
    ARGS_SPEC,
    CROSS_TOOL_REASON_CODES,
    REASON_CODES_BY_TOOL,
    TOOL_IDS,
)


_TOOL_BLURBS = {
    "music.search_play":    "Find music and start playback or queue it.",
    "message.compose_send": "Draft a message and optionally send it to a contact.",
    "route.plan_navigate":  "Plan a route to a destination and optionally start navigation.",
    "search.web":           "Issue a general web search and return results.",
    "answer.direct":        "Answer the user directly without invoking an external tool.",
}


def _args_block(tool: str) -> str:
    spec = ARGS_SPEC[tool]
    lines = []
    for k, s in spec.items():
        bits = [f'"{k}": {s["type"]}']
        if s.get("required"):
            bits.append("REQUIRED")
        if s.get("nullable"):
            bits.append("nullable")
        if "enum" in s:
            bits.append("enum=" + ",".join(s["enum"]))
        if "items_enum" in s:
            bits.append("items_enum=" + ",".join(s["items_enum"]))
        if "min" in s or "max" in s:
            bits.append(f"range=[{s.get('min','-')},{s.get('max','-')}]")
        lines.append("    " + " | ".join(bits))
    return "\n".join(lines)


def _reason_block() -> str:
    lines = []
    for tool in TOOL_IDS:
        lines.append(f'  reason_code for {tool}: ' + ", ".join(REASON_CODES_BY_TOOL[tool]))
    lines.append(f'  reason_code cross_tool: ' + ", ".join(CROSS_TOOL_REASON_CODES))
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are a router. Given the user's utterance, output ONE JSON object that matches the frozen contract below. Output JSON only — no prose, no code fences, no commentary.

Allowed tools (pick exactly one):
{chr(10).join(f"  - {t}: {_TOOL_BLURBS[t]}" for t in TOOL_IDS)}

The JSON object MUST have these top-level keys, in this order, and no others:
  "tool": one of the 5 tools above (string)
  "args": object whose shape depends on tool (see below)
  "needs_clarification": boolean
  "clarification_question": string when needs_clarification=true, else null
  "confidence": float in [0.0, 1.0]
  "reason_code": one short string from the allowed vocabulary for the chosen tool

Args per tool (use these EXACT keys):
  music.search_play:
{_args_block("music.search_play")}
  message.compose_send:
{_args_block("message.compose_send")}
  route.plan_navigate:
{_args_block("route.plan_navigate")}
  search.web:
{_args_block("search.web")}
  answer.direct:
{_args_block("answer.direct")}

Reason codes (controlled vocabulary — pick one only):
{_reason_block()}

Rules:
  1. Use the exact key names. Do NOT use "arguments" — use "args". Do NOT use "message" — use "message_body". Do NOT add keys outside the lists above (no "urgency", "priority", "user", "system").
  2. If a required arg is missing or unresolvable from the utterance, set needs_clarification=true and write a one-sentence clarification_question (max 140 chars).
  3. needs_clarification=false REQUIRES clarification_question=null.
  4. confidence is your subjective probability the chosen route is correct.
  5. reason_code MUST come from the vocabulary above for the chosen tool, or from cross_tool when ambiguity is the dominant signal.
  6. Every enum-typed arg must use one of the listed values verbatim — for route.plan_navigate.mode use exactly drive | transit | walk | bike (Chinese 公交/坐公交/坐地铁 -> "transit", 自行车/骑车 -> "bike", 走/走路 -> "walk", 开车 -> "drive").
  7. Output exactly one JSON object, with all six top-level keys present (tool, args, needs_clarification, clarification_question, confidence, reason_code), then stop. Do NOT emit a second object, a code fence, or any text after the closing brace.
  8. needs_clarification, clarification_question, confidence, reason_code MUST be siblings of "tool" at the top level of the JSON object. They MUST NOT be placed inside "args". Args contains only the per-tool fields listed above — nothing else."""


FEW_SHOT_EXAMPLES: list[tuple[str, dict[str, Any]]] = [
    ("Play some lo-fi for studying", {
        "tool": "music.search_play",
        "args": {"query": None, "mood": "focus", "genre": "lo-fi",
                 "artist": None, "activity": "study", "play_now": True},
        "needs_clarification": False, "clarification_question": None,
        "confidence": 0.92, "reason_code": "activity_soundtrack",
    }),
    ("Tell John I'll be 10 min late", {
        "tool": "message.compose_send",
        "args": {"recipient": "John", "message_body": "I'll be 10 min late",
                 "send_now": False},
        "needs_clarification": False, "clarification_question": None,
        "confidence": 0.88, "reason_code": "direct_send",
    }),
    ("send a text", {
        "tool": "message.compose_send",
        "args": {"recipient": None, "message_body": "", "send_now": False},
        "needs_clarification": True,
        "clarification_question": "Who should I send the message to, and what should it say?",
        "confidence": 0.4, "reason_code": "missing_recipient",
    }),
    ("how big is the moon", {
        "tool": "answer.direct",
        "args": {"response_text": "The Moon's diameter is about 3,474 km."},
        "needs_clarification": False, "clarification_question": None,
        "confidence": 0.9, "reason_code": "already_known",
    }),
    # FIX_B — Chinese transit term must map to mode="transit".
    ("用公交回去", {
        "tool": "route.plan_navigate",
        "args": {"destination": "home", "mode": "transit",
                 "depart_time": None, "avoid": None, "navigate_now": True},
        "needs_clarification": False, "clarification_question": None,
        "confidence": 0.85, "reason_code": "direct_navigate",
    }),
    # FIX_D — small-talk: meta keys (needs_clarification/.../reason_code) at TOP LEVEL,
    # NOT inside args. args must contain only response_text.
    ("thanks!", {
        "tool": "answer.direct",
        "args": {"response_text": "You're welcome!"},
        "needs_clarification": False, "clarification_question": None,
        "confidence": 0.9, "reason_code": "small_talk",
    }),
]


def build_messages(utterance: str, *, with_examples: bool = True) -> list[dict[str, str]]:
    """Build a chat-template message list. The caller renders it with the model's tokenizer."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if with_examples:
        for u, label in FEW_SHOT_EXAMPLES:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": json.dumps(label, ensure_ascii=False)})
    msgs.append({"role": "user", "content": utterance})
    return msgs


__all__ = ["SYSTEM_PROMPT", "FEW_SHOT_EXAMPLES", "build_messages"]

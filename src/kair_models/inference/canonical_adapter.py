"""canonical_output_adapter — strict frozen-contract gate for any router decoder output.

The router emits one JSON object. This adapter is the only path from "decoder text"
to "consumable label". It does three things, in order:

  1. parse              raw text -> dict       (failure code: invalid_json)
  2. normalize          dict     -> dict       (rename a CLOSED set of well-known
                                                drift keys to frozen names; default-fill
                                                missing required scalars; everything else
                                                becomes a violation, never silently dropped)
  3. validate           dict     -> violations (per-tool args shape, reason_code vocab,
                                                confidence range, clarification cross-field rule,
                                                clarification length)

The output is always a 4-tuple-shaped dict:
  {
    "prediction":     <canonical label dict OR None if unrecoverable>,
    "raw_text":       <original text>,
    "violations":     [<typed violation code>, ...],
    "schema_locked":  <bool — true iff prediction != None and violations == []>,
  }

Violations are FACTS, not opinions. A prediction that survived normalization but
failed validation is still returned (so eval can score what the model "tried" to say),
but `schema_locked` is False — and Round-1 pre-gate consumes only `schema_locked == True`.

This module has zero non-stdlib deps. Contract definitions are mirrored from
contracts.py (which mirrors tools.yaml + labels.yaml).
"""
from __future__ import annotations

import json
import re
from typing import Any

from kair_models.contracts import (
    ARGS_SPEC,
    CLARIFICATION_MAX_CHARS,
    CROSS_TOOL_REASON_CODES,
    REASON_CODES_BY_TOOL,
    TOOL_IDS,
    default_args,
)


FROZEN_LABEL_KEYS = (
    "tool",
    "args",
    "needs_clarification",
    "clarification_question",
    "confidence",
    "reason_code",
)

# Closed set of legal renames at the LABEL level (top-level keys of the JSON object).
# Anything not in this map and not in FROZEN_LABEL_KEYS is an extra-field violation.
LABEL_KEY_RENAMES: dict[str, str] = {
    "arguments": "args",
    "params": "args",
    "parameters": "args",
    "tool_name": "tool",
    "tool_id": "tool",
    "function": "tool",
    "function_name": "tool",
    "needsClarification": "needs_clarification",
    "needs_clarify": "needs_clarification",
    "clarify": "needs_clarification",
    "clarification": "clarification_question",
    "clarification_q": "clarification_question",
    "question": "clarification_question",
    "conf": "confidence",
    "score": "confidence",
    "reason": "reason_code",
    "reasonCode": "reason_code",
}

# Closed set of legal renames inside `args` for message.compose_send.
# (User directive: arguments->args is at the LABEL level; message->message_body is INSIDE args.)
ARG_KEY_RENAMES: dict[str, dict[str, str]] = {
    "music.search_play": {
        "song": "query",
        "track": "query",
        "title": "query",
        "search": "query",
        "play": "play_now",
        "playNow": "play_now",
    },
    "message.compose_send": {
        "message": "message_body",
        "body": "message_body",
        "text": "message_body",
        "content": "message_body",
        "messageBody": "message_body",
        "to": "recipient",
        "contact": "recipient",
        "recipientName": "recipient",
        "send": "send_now",
        "sendNow": "send_now",
        "send_immediately": "send_now",
    },
    "route.plan_navigate": {
        "to": "destination",
        "dest": "destination",
        "address": "destination",
        "place": "destination",
        "transport": "mode",
        "transportation": "mode",
        "travel_mode": "mode",
        "travelMode": "mode",
        "departure": "depart_time",
        "departTime": "depart_time",
        "leave_at": "depart_time",
        "navigate": "navigate_now",
        "navigateNow": "navigate_now",
        "start_navigation": "navigate_now",
    },
    "search.web": {
        "q": "query",
        "search": "query",
        "search_query": "query",
        "term": "query",
        "freshness": "recency",
        "time_window": "recency",
        "limit": "count",
        "n": "count",
        "num": "count",
    },
    "answer.direct": {
        "answer": "response_text",
        "response": "response_text",
        "text": "response_text",
        "reply": "response_text",
        "responseText": "response_text",
    },
}


# ---- 1) parse ----------------------------------------------------------------

_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.+?)\s*```", re.DOTALL)
_DECODER = json.JSONDecoder()


def _raw_decode_from_first_brace(text: str) -> tuple[dict | None, str | None]:
    """Find the first '{' and ask json.JSONDecoder to consume one JSON value from
    that position. Trailing garbage after the value is allowed and ignored.

    Returns (obj_or_None, recovery_kind_or_None) where recovery_kind explains how
    the value was salvaged (used to flag the violation downstream)."""
    i = text.find("{")
    if i < 0:
        return None, None
    try:
        obj, end = _DECODER.raw_decode(text, i)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    leftover = text[end:].strip()
    return obj, ("recovered_from_first_object" if leftover else None)


def _brace_repair(text: str) -> tuple[dict | None, str | None]:
    """FIX_A — brace-repair recovery for the unclosed_outer_brace failure mode.

    Walk left-to-right from the first '{' tracking brace depth and string state.
    If we hit a NEWLINE while depth >= 1 (model started a fresh object before
    closing the first), truncate there. Then trim a trailing comma if present,
    and append the missing trailing '}' chars to balance depth before retrying
    json.loads. Returns (obj, 'recovered_via_brace_repair') on success.
    """
    i = text.find("{")
    if i < 0:
        return None, None

    depth = 0
    in_string = False
    escape = False
    truncate_at: int | None = None
    closed_normally = False

    for pos in range(i, len(text)):
        ch = text[pos]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                closed_normally = True
                break
            continue
        if ch == "\n" and depth >= 1:
            truncate_at = pos
            break

    if closed_normally:
        # Outer object closed cleanly; raw_decode would have handled this. Bail.
        return None, None

    if truncate_at is None:
        truncate_at = len(text)

    head = text[i:truncate_at].rstrip()
    while head.endswith(","):
        head = head[:-1].rstrip()

    rdepth = 0
    rin = False
    resc = False
    for ch in head:
        if resc:
            resc = False
            continue
        if rin:
            if ch == "\\":
                resc = True
            elif ch == '"':
                rin = False
            continue
        if ch == '"':
            rin = True
            continue
        if ch == "{":
            rdepth += 1
        elif ch == "}":
            rdepth -= 1

    candidate = head + ("}" * rdepth) if rdepth > 0 else head
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    return obj, "recovered_via_brace_repair"


def parse_raw(raw: str) -> tuple[dict | None, list[str]]:
    """Strict JSON -> fenced-code -> raw_decode-first-object -> brace-repair. Returns (obj_or_None, violations)."""
    if raw is None:
        return None, ["empty_output"]
    text = raw.strip()
    if not text:
        return None, ["empty_output"]

    try:
        return json.loads(text), []
    except json.JSONDecodeError:
        pass

    m = _FENCED_BLOCK.search(text)
    if m:
        try:
            return json.loads(m.group(1)), ["recovered_from_code_fence"]
        except json.JSONDecodeError:
            pass

    obj, recov = _raw_decode_from_first_brace(text)
    if obj is not None:
        return obj, ([recov] if recov else [])

    obj, recov = _brace_repair(text)
    if obj is not None:
        return obj, ([recov] if recov else [])

    return None, ["invalid_json"]


# ---- 2) normalize ------------------------------------------------------------

def _rename_label_keys(obj: dict) -> tuple[dict, list[str]]:
    """Rename known label-level drift keys to frozen names.
    Returns (new_obj, violations_for_unrenamable_extras).
    """
    out: dict[str, Any] = {}
    violations: list[str] = []
    for k, v in obj.items():
        canonical = LABEL_KEY_RENAMES.get(k, k)
        if canonical in FROZEN_LABEL_KEYS:
            if canonical != k:
                violations.append(f"renamed_label_key:{k}->{canonical}")
            if canonical in out:
                violations.append(f"duplicate_label_key:{canonical}")
                continue
            out[canonical] = v
        else:
            violations.append(f"extra_label_key:{k}")
    return out, violations


def _rename_arg_keys(tool: str, args: dict) -> tuple[dict, list[str]]:
    """Rename known arg-level drift keys to frozen names for a given tool.
    Extra (post-rename) keys are flagged but kept in the output for visibility.
    """
    if not isinstance(args, dict):
        return {}, ["args_not_object"]
    rename_map = ARG_KEY_RENAMES.get(tool, {})
    spec = ARGS_SPEC.get(tool, {})
    out: dict[str, Any] = {}
    violations: list[str] = []
    for k, v in args.items():
        canonical = rename_map.get(k, k)
        if canonical in spec:
            if canonical != k:
                violations.append(f"renamed_arg_key[{tool}]:{k}->{canonical}")
            out[canonical] = v
        else:
            violations.append(f"extra_arg_key[{tool}]:{k}")
            out[k] = v
    return out, violations


def _fill_required_defaults(tool: str, args: dict) -> tuple[dict, list[str]]:
    """Fill required scalars that have a documented safe default. Track filled keys."""
    spec = ARGS_SPEC.get(tool, {})
    out = dict(args)
    filled: list[str] = []
    canonical = default_args(tool)
    for k, s in spec.items():
        if s["required"] and k not in out:
            out[k] = canonical[k]
            filled.append(f"defaulted_required_arg[{tool}]:{k}={canonical[k]!r}")
    # Also fill nullable optionals so dev/test/runtime evaluators see a fully-keyed object.
    for k, s in spec.items():
        if not s["required"] and k not in out:
            out[k] = canonical[k]
    return out, filled


_DEFAULT_REASON_CODE_BY_TOOL = {
    "music.search_play":    "playback_intent",
    "message.compose_send": "direct_send",
    "route.plan_navigate":  "direct_navigate",
    "search.web":           "factual_lookup",
    "answer.direct":        "already_known",
}

# FIX_D — closed set of label-level meta keys that the base model occasionally
# misplaces inside `args`. The adapter relocates them to top level (mirror of the
# label-level `arguments->args` rename pattern). NEVER relocates anything outside
# this closed set.
_LABEL_META_KEYS = ("needs_clarification", "clarification_question",
                    "confidence", "reason_code")


def _relocate_misplaced_meta_keys(obj: dict) -> list[str]:
    """If model placed top-level meta keys inside args, move them up.
    Closed deterministic relocation. Visible via 'relocated_meta_key:args->X'."""
    args = obj.get("args")
    if not isinstance(args, dict):
        return []
    violations: list[str] = []
    for mk in _LABEL_META_KEYS:
        if mk in args and mk not in obj:
            obj[mk] = args.pop(mk)
            violations.append(f"relocated_meta_key:args->{mk}")
    obj["args"] = args
    return violations


def _default_fill_meta_keys(obj: dict, tool: str | None) -> list[str]:
    """Default-fill missing top-level meta keys with safe values when a recoverable
    object is otherwise present. Each fill is recorded as a visible violation
    (`defaulted_label_key:<k>`). The fill set is closed and deterministic."""
    violations: list[str] = []
    if "needs_clarification" not in obj:
        obj["needs_clarification"] = False
        violations.append("defaulted_label_key:needs_clarification=False")
    if "clarification_question" not in obj:
        if obj.get("needs_clarification") is True:
            obj["clarification_question"] = "Could you clarify what you meant?"
            violations.append("defaulted_label_key:clarification_question=<placeholder>")
        else:
            obj["clarification_question"] = None
            violations.append("defaulted_label_key:clarification_question=null")
    if "confidence" not in obj:
        obj["confidence"] = 0.5
        violations.append("defaulted_label_key:confidence=0.5")
    if "reason_code" not in obj:
        rc = _DEFAULT_REASON_CODE_BY_TOOL.get(tool, "context_insufficient")
        obj["reason_code"] = rc
        violations.append(f"defaulted_label_key:reason_code={rc!r}")
    return violations


def normalize(obj: dict) -> tuple[dict, list[str]]:
    """Normalize a raw decoder dict into a canonical-shaped (but not yet validated) dict.
    Returns (normalized, violations).
    """
    violations: list[str] = []

    if not isinstance(obj, dict):
        return {}, ["root_not_object"]

    obj, label_v = _rename_label_keys(obj)
    violations.extend(label_v)

    tool = obj.get("tool")
    if isinstance(tool, str):
        tool = tool.strip()
        # Some decoders emit "music_search_play" with underscores instead of dots.
        candidate_with_dot = tool.replace("_", ".") if tool.count(".") == 0 else tool
        if candidate_with_dot in TOOL_IDS and candidate_with_dot != tool:
            violations.append(f"renamed_tool:{tool}->{candidate_with_dot}")
            tool = candidate_with_dot
        obj["tool"] = tool

    if isinstance(tool, str) and tool in TOOL_IDS:
        # FIX_D — relocate misplaced top-level meta keys out of args first.
        violations.extend(_relocate_misplaced_meta_keys(obj))
        raw_args = obj.get("args", {}) if "args" in obj else {}
        args, arg_v = _rename_arg_keys(tool, raw_args)
        violations.extend(arg_v)
        args, fill_v = _fill_required_defaults(tool, args)
        violations.extend(fill_v)
        obj["args"] = args
    # If tool is missing/wrong, leave args alone — validate() will mark it.

    # FIX_A — default-fill missing top-level meta keys (closed, deterministic, visible).
    if isinstance(tool, str) and tool in TOOL_IDS:
        violations.extend(_default_fill_meta_keys(obj, tool))

    return obj, violations


# ---- 3) validate -------------------------------------------------------------

_BOOL_SET = {True, False}


def _check_args_shape(tool: str, args: dict) -> list[str]:
    spec = ARGS_SPEC.get(tool, {})
    violations: list[str] = []
    if not isinstance(args, dict):
        return ["args_not_object"]

    expected_keys = set(spec.keys())
    seen_keys = set(args.keys())

    for k in seen_keys - expected_keys:
        violations.append(f"unknown_arg[{tool}]:{k}")

    for k, s in spec.items():
        if s["required"] and k not in args:
            violations.append(f"missing_required_arg[{tool}]:{k}")
            continue
        if k not in args:
            continue
        v = args[k]
        if v is None:
            if not s.get("nullable", False):
                violations.append(f"null_disallowed_arg[{tool}]:{k}")
            continue
        t = s["type"]
        type_ok = (
            (t == "string"  and isinstance(v, str)) or
            (t == "boolean" and isinstance(v, bool)) or
            (t == "integer" and isinstance(v, bool) is False and isinstance(v, int)) or
            (t == "array"   and isinstance(v, list))
        )
        if not type_ok:
            violations.append(f"arg_type_mismatch[{tool}]:{k}={type(v).__name__}!={t}")
            continue
        # Enum.
        if "enum" in s and v not in s["enum"]:
            violations.append(f"arg_enum_violation[{tool}]:{k}={v!r}")
        # Integer range.
        if t == "integer":
            if "min" in s and v < s["min"]:
                violations.append(f"arg_int_min[{tool}]:{k}={v}<{s['min']}")
            if "max" in s and v > s["max"]:
                violations.append(f"arg_int_max[{tool}]:{k}={v}>{s['max']}")
        # Array items enum.
        if t == "array" and "items_enum" in s:
            for item in v:
                if item not in s["items_enum"]:
                    violations.append(f"arg_array_item_enum[{tool}]:{k}={item!r}")
    return violations


def validate(obj: dict) -> list[str]:
    """Validate a normalized dict against the frozen label contract.
    Returns a list of typed violation codes (empty == fully schema-locked).
    """
    violations: list[str] = []

    # Required keys at the label level.
    for k in FROZEN_LABEL_KEYS:
        if k not in obj:
            violations.append(f"missing_label_key:{k}")

    tool = obj.get("tool")
    if not isinstance(tool, str):
        violations.append("tool_not_string")
        tool = None
    elif tool not in TOOL_IDS:
        violations.append(f"tool_not_in_enum:{tool}")
        tool = None

    if tool is not None:
        violations.extend(_check_args_shape(tool, obj.get("args", {})))

    needs_clar = obj.get("needs_clarification")
    if needs_clar not in _BOOL_SET:
        violations.append(f"needs_clarification_not_bool:{type(needs_clar).__name__}")

    clar_q = obj.get("clarification_question")
    if needs_clar is True:
        if not (isinstance(clar_q, str) and clar_q.strip()):
            violations.append("clarification_question_required_when_clarify_true")
        elif len(clar_q) > CLARIFICATION_MAX_CHARS:
            violations.append(f"clarification_question_too_long:{len(clar_q)}>{CLARIFICATION_MAX_CHARS}")
    elif needs_clar is False:
        if clar_q is not None:
            violations.append("clarification_question_must_be_null_when_clarify_false")

    conf = obj.get("confidence")
    if not (isinstance(conf, (int, float)) and not isinstance(conf, bool)):
        violations.append(f"confidence_not_number:{type(conf).__name__}")
    else:
        if conf < 0.0 or conf > 1.0:
            violations.append(f"confidence_out_of_range:{conf}")

    rc = obj.get("reason_code")
    if not isinstance(rc, str):
        violations.append("reason_code_not_string")
    else:
        legal = set(CROSS_TOOL_REASON_CODES)
        if tool is not None:
            legal |= set(REASON_CODES_BY_TOOL.get(tool, ()))
        if rc not in legal:
            violations.append(f"reason_code_not_in_vocab[{tool}]:{rc}")

    return violations


# ---- public entry ------------------------------------------------------------

def adapt(raw: str) -> dict:
    """parse + normalize + validate in one call. Always returns a structured result."""
    obj, parse_v = parse_raw(raw)
    if obj is None:
        return {
            "prediction": None,
            "raw_text": raw,
            "violations": parse_v,
            "schema_locked": False,
        }
    normalized, norm_v = normalize(obj)
    val_v = validate(normalized)
    violations = parse_v + norm_v + val_v

    # Hard-rule violations that must zero out schema_locked even if individually they
    # might look like "just a rename": ANY extra label key, ANY extra arg key, ANY
    # unknown reason_code, ANY arg_enum_violation, ANY confidence_out_of_range, ANY
    # clarification cross-field violation. Renames and defaulted-required-args alone
    # do NOT zero schema_locked (they are visible in the violations list, so analysis
    # can still slice on them).
    hard_violation = any(
        v.startswith(("extra_label_key:", "extra_arg_key[", "unknown_arg[",
                      "reason_code_not_in_vocab", "arg_enum_violation[",
                      "confidence_out_of_range", "confidence_not_number",
                      "tool_not_in_enum", "tool_not_string",
                      "missing_required_arg[", "arg_type_mismatch[",
                      "null_disallowed_arg[", "arg_int_min", "arg_int_max",
                      "arg_array_item_enum[", "clarification_question_required",
                      "clarification_question_must_be_null",
                      "clarification_question_too_long",
                      "needs_clarification_not_bool",
                      "missing_label_key:", "args_not_object",
                      "root_not_object", "invalid_json", "empty_output",
                      "duplicate_label_key:"))
        for v in violations
    )
    return {
        "prediction": normalized if not hard_violation else None,
        "raw_text": raw,
        "violations": violations,
        "schema_locked": (not hard_violation),
    }


__all__ = [
    "adapt",
    "parse_raw",
    "normalize",
    "validate",
    "FROZEN_LABEL_KEYS",
    "LABEL_KEY_RENAMES",
    "ARG_KEY_RENAMES",
]

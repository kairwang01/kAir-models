"""Contract constants mirrored from configs/global/tools.yaml + configs/global/labels.yaml.

Importable with zero deps. The YAML files are the source of truth; this module exists so
runtime / dataset / eval code does not have to parse YAML on every call.

A drift check (verify_against_yaml) reads the YAMLs and asserts equality. Run it from
tests or scripts/validate_contracts.py before any release.
"""
from __future__ import annotations
from pathlib import Path

TOOL_IDS = (
    "music.search_play",
    "message.compose_send",
    "route.plan_navigate",
    "search.web",
    "answer.direct",
)

REASON_CODES_BY_TOOL = {
    "music.search_play":    ("playback_intent", "mood_request", "artist_request",
                             "genre_request", "activity_soundtrack", "resume_or_continue"),
    "message.compose_send": ("direct_send", "missing_recipient", "missing_body",
                             "ambiguous_recipient", "delayed_send"),
    "route.plan_navigate":  ("direct_navigate", "missing_destination", "mode_change",
                             "schedule_navigate", "alternative_route"),
    "search.web":           ("factual_lookup", "news_recency", "exploratory", "definition"),
    "answer.direct":        ("small_talk", "already_known", "meta_app_question",
                             "out_of_scope_acknowledged"),
}
CROSS_TOOL_REASON_CODES = ("low_confidence_clarify", "tied_top_two", "context_insufficient")

ALL_REASON_CODES = set(CROSS_TOOL_REASON_CODES)
for _codes in REASON_CODES_BY_TOOL.values():
    ALL_REASON_CODES.update(_codes)

CONFIDENCE_THRESHOLDS = {
    "accept_no_clarify": 0.80,
    "require_clarify_below": 0.55,
    "fallback_to_answer_direct_below": 0.30,
}
ECE_TARGET_MAX = 0.06
CLARIFICATION_MAX_CHARS = 140

ACTIVE_SURFACES = ("chat", "home", "lockscreen", "share_sheet", "widget", "voice")
DAYPARTS = ("morning", "midday", "afternoon", "evening", "night", "late_night")
MOTION_CONTEXTS = ("stationary", "walking", "transit", "drive", "bike", "unknown")

ARGS_SPEC = {
    "music.search_play": {
        "query":    {"type": "string",  "nullable": True,  "required": False},
        "mood":     {"type": "string",  "nullable": True,  "required": False,
                     "enum": ["relaxing", "focus", "energetic", "sad",
                              "romantic", "party", "sleep", "study"]},
        "genre":    {"type": "string",  "nullable": True,  "required": False},
        "artist":   {"type": "string",  "nullable": True,  "required": False},
        "activity": {"type": "string",  "nullable": True,  "required": False,
                     "enum": ["commute", "workout", "work", "sleep",
                              "drive", "cooking", "study"]},
        "play_now": {"type": "boolean", "nullable": False, "required": True},
    },
    "message.compose_send": {
        "recipient":    {"type": "string",  "nullable": True,  "required": False},
        "message_body": {"type": "string",  "nullable": False, "required": True},
        "send_now":     {"type": "boolean", "nullable": False, "required": True},
    },
    "route.plan_navigate": {
        "destination":  {"type": "string",  "nullable": True,  "required": False},
        "mode":         {"type": "string",  "nullable": True,  "required": False,
                         "enum": ["drive", "transit", "walk", "bike"]},
        "depart_time":  {"type": "string",  "nullable": True,  "required": False},
        "avoid":        {"type": "array",   "nullable": True,  "required": False,
                         "items_enum": ["tolls", "highways", "ferries"]},
        "navigate_now": {"type": "boolean", "nullable": False, "required": True},
    },
    "search.web": {
        "query":   {"type": "string",  "nullable": False, "required": True},
        "recency": {"type": "string",  "nullable": True,  "required": False,
                    "enum": ["past_hour", "past_day", "past_week",
                             "past_month", "past_year", "all_time"]},
        "count":   {"type": "integer", "nullable": True,  "required": False,
                    "min": 1, "max": 20},
    },
    "answer.direct": {
        "response_text": {"type": "string", "nullable": False, "required": True},
    },
}


def default_args(tool_id: str) -> dict:
    """Canonical fully-keyed args object for a tool, with nullable fields set to null
    and required scalars set to safe per-tool defaults."""
    out = {}
    for k, spec in ARGS_SPEC[tool_id].items():
        if spec.get("nullable") and not spec["required"]:
            out[k] = None
        else:
            t = spec["type"]
            out[k] = "" if t == "string" else False if t == "boolean" else 0 if t == "integer" else []
    # Tool-specific defaults from tools.yaml.
    if tool_id == "music.search_play":     out["play_now"] = True
    if tool_id == "message.compose_send":  out["send_now"] = False
    if tool_id == "route.plan_navigate":   out["navigate_now"] = True
    if tool_id == "search.web":            out["recency"] = "all_time"; out["count"] = 5
    return out


REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_YAML = REPO_ROOT / "configs/global/tools.yaml"
LABELS_YAML = REPO_ROOT / "configs/global/labels.yaml"
ROUTER_SAMPLE_SCHEMA = REPO_ROOT / "data/schemas/router_sample.schema.json"


def verify_against_yaml() -> list[str]:
    """Returns a list of drift findings; empty list = in sync. Requires PyYAML."""
    import yaml  # type: ignore
    findings: list[str] = []
    tools = yaml.safe_load(TOOLS_YAML.read_text())
    labels = yaml.safe_load(LABELS_YAML.read_text())
    yaml_tool_ids = tuple(t["id"] for t in tools["tools"])
    if yaml_tool_ids != TOOL_IDS:
        findings.append(f"TOOL_IDS drift: yaml={yaml_tool_ids} code={TOOL_IDS}")
    yaml_labels = tuple(labels["tool_labels"])
    if yaml_labels != TOOL_IDS:
        findings.append(f"labels.yaml#tool_labels != TOOL_IDS: {yaml_labels}")
    for tool, codes in REASON_CODES_BY_TOOL.items():
        yaml_codes = tuple(labels["reason_codes"].get(tool, ()))
        if yaml_codes != codes:
            findings.append(f"reason_codes drift for {tool}: yaml={yaml_codes} code={codes}")
    yaml_cross = tuple(labels["reason_codes"].get("cross_tool", ()))
    if yaml_cross != CROSS_TOOL_REASON_CODES:
        findings.append(f"cross_tool reason_codes drift: yaml={yaml_cross}")
    return findings


if __name__ == "__main__":
    findings = verify_against_yaml()
    if findings:
        print("DRIFT detected:")
        for f in findings:
            print(" -", f)
        raise SystemExit(2)
    print("contracts.py in sync with tools.yaml + labels.yaml")

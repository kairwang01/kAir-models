"""Runtime replay-export ingestion for round-0 dataset building."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import yaml  # type: ignore

from kair_models.contracts import default_args


RUNTIME_SOURCE_LABEL = "production_feedback"
BRIDGE_KINDS = ("decision_direct", "accepted_path", "completed_path", "dismissed_path")
EMPTY_PROMPT_PLACEHOLDER = "[runtime-empty-prompt]"
NAVIGATION_TERMS = (
    "route", "navigate", "navigation", "go to", "take me", "directions", "drive", "walk", "bike", "transit"
)
LOCAL_SEARCH_TERMS = (
    "nearby", "find", "search", "look up", "closest", "pharmacy", "restaurant", "coffee", "store", "shop"
)
MUSIC_AMBIGUOUS_MARKERS = (
    "play that again", "put something on", "resume the song", "play what i had before",
    "music please", "start something good", "continue the last track", "play it again",
    "put on that mix", "give me music", "same song as before", "queue the last one",
)
MESSAGE_MISSING_BODY_MARKERS = (
    "send a message", "write back", "reply to that", "send it", "draft a text", "message the group", "send that note",
)
MESSAGE_AMBIGUOUS_RECIPIENT_MARKERS = (
    "tell him", "text her", "let them know", "tell my friend", "message the group",
)
ROUTE_AMBIGUOUS_MARKERS = (
    "let's go", "get me there", "head out now", "take me somewhere nearby", "route me",
    "how do i get there", "let's leave", "start navigation", "take me to the place",
    "head that way", "let's get moving", "how do i go",
)
SEARCH_AMBIGUOUS_MARKERS = (
    "look it up", "search for something", "can you check that", "find it online", "look into it",
    "search that", "google it", "check the web", "find more info", "pull it up", "look this up", "search please",
)
ANSWER_AMBIGUOUS_MARKERS = (
    "do the thing", "help me with this", "what now", "fix it", "make it happen", "do something",
    "figure it out", "handle that", "what should happen", "help", "can you do it", "take care of it",
)
CN = re.compile(r"[\u4e00-\u9fff]")
MESSAGE_PATTERN = re.compile(r"(?i)^(?:text|message|tell)\s+([A-Za-z][A-Za-z'.-]+)\s+(.*)$")


def infer_language_tag(text: str) -> str:
    return "zh-CN" if CN.search(text) else "en-CA"


def humanize_candidate_id(candidate_id: str | None) -> str:
    if not candidate_id:
        return "recommended option"
    parts = candidate_id.split("-")
    if parts and parts[0] in {"maps", "music", "video", "chat", "store", "ai"}:
        parts = parts[1:]
    if parts[:2] == ["route", "compare"]:
        return "route options"
    return " ".join(parts) if parts else candidate_id.replace("-", " ")


def summarize_recent_behavior(entries: list[dict]) -> list[str]:
    out: list[str] = []
    for entry in entries:
        stage = entry.get("stage") or "unknown"
        subject = entry.get("subject") or "unknown"
        candidate = entry.get("candidateId")
        surface = entry.get("surface")
        parts = [stage, subject]
        if candidate:
            parts.append(str(candidate))
        if surface:
            parts.append(str(surface))
        out.append(" ".join(parts))
    return out[:16]


def ensure_list_str(values: list | None) -> list[str]:
    return [str(v) for v in values or []]


def index_in_list(item: str | None, ordered: list[str]) -> int | None:
    if not item:
        return None
    try:
        return ordered.index(item)
    except ValueError:
        return None


def terminal_outcome(export: dict) -> str | None:
    for event in reversed(export.get("events", [])):
        if event.get("type") in {"dismiss", "completion", "abandon"}:
            return event.get("type")
    return None


def feedback_kinds(export: dict) -> list[str]:
    return [str(event["feedbackOption"]) for event in export.get("events", []) if event.get("feedbackOption")]


def foldback_markers(export: dict) -> dict:
    added_intent_tags: list[str] = []
    resolved_object_ids: list[str] = []
    dismissed_object_ids: list[str] = []
    surface_outcomes: list[str] = []
    for payload in export.get("executionReturns", []):
        delta = payload.get("returnContextDelta", {})
        added_intent_tags.extend(ensure_list_str(delta.get("addedIntentTags")))
        resolved_object_ids.extend(ensure_list_str(delta.get("resolvedObjectIds")))
        dismissed_object_ids.extend(ensure_list_str(delta.get("dismissedObjectIds")))
        surface = payload.get("executionSurfaceType") or "unknown"
        outcome = payload.get("outcome") or "unknown"
        surface_outcomes.append(f"{surface}:{outcome}")
    return {
        "has_foldback": bool(added_intent_tags or resolved_object_ids or dismissed_object_ids or surface_outcomes),
        "added_intent_tags": sorted(set(added_intent_tags)),
        "resolved_object_ids": sorted(set(resolved_object_ids)),
        "dismissed_object_ids": sorted(set(dismissed_object_ids)),
        "surface_outcomes": sorted(set(surface_outcomes)),
    }


def extract_candidate_ids(export: dict, event_type: str) -> list[str]:
    return [
        str(event["candidateId"])
        for event in export.get("events", [])
        if event.get("type") == event_type and event.get("candidateId")
    ]


def candidate_metadata(export: dict, candidate_id: str | None) -> dict[str, str | None]:
    decision = export.get("decision", {})
    if not candidate_id:
        return {
            "object_type": decision.get("objectType"),
            "surface": decision.get("executionSurfaceType"),
        }
    for event in export.get("events", []):
        if event.get("candidateId") == candidate_id:
            return {
                "object_type": event.get("objectType") or decision.get("objectType"),
                "surface": event.get("executionSurfaceType") or decision.get("executionSurfaceType"),
            }
    return {
        "object_type": decision.get("objectType"),
        "surface": decision.get("executionSurfaceType"),
    }


def normalize_destination(text: str) -> str:
    cleaned = text.strip()
    lowered = cleaned.lower()
    if lowered.startswith("find a "):
        return cleaned[7:]
    if lowered.startswith("find "):
        return cleaned[5:]
    return cleaned


def projection_seed_query(prompt: str, candidate_id: str | None) -> tuple[str, str]:
    clean_prompt = prompt.strip()
    if clean_prompt:
        return clean_prompt, "prompt"
    phrase = humanize_candidate_id(candidate_id)
    if phrase == "pharmacy":
        phrase = "nearby pharmacy"
    return phrase, "candidate_slug"


def clean_message_body(text: str) -> str:
    body = text.strip()
    if body.lower().startswith("that "):
        body = body[5:]
    return body.strip()


def extract_message_fields(prompt: str) -> tuple[str | None, str | None]:
    match = MESSAGE_PATTERN.match(prompt.strip())
    if not match:
        return None, None
    recipient = match.group(1).strip() or None
    body = clean_message_body(match.group(2))
    return recipient, body or None


def fallback_entity_label(candidate_id: str | None, fallback: str) -> str:
    humanized = humanize_candidate_id(candidate_id)
    return fallback if humanized.startswith("target ") else humanized


def is_music_prompt_ambiguous(prompt_lower: str) -> bool:
    return prompt_lower in MUSIC_AMBIGUOUS_MARKERS


def message_clarification_reason(prompt: str) -> str | None:
    prompt_lower = prompt.lower().strip()
    if prompt_lower in MESSAGE_MISSING_BODY_MARKERS:
        return "missing_body"
    if any(marker in prompt_lower for marker in MESSAGE_AMBIGUOUS_RECIPIENT_MARKERS):
        return "ambiguous_recipient"
    if prompt_lower.startswith(("text ", "message ", "tell ")):
        recipient, body = extract_message_fields(prompt)
        if recipient is None:
            return "missing_recipient"
        if body is None:
            return "missing_body"
    return None


def is_route_prompt_ambiguous(prompt_lower: str) -> bool:
    return prompt_lower in ROUTE_AMBIGUOUS_MARKERS


def is_search_prompt_ambiguous(prompt_lower: str) -> bool:
    return prompt_lower in SEARCH_AMBIGUOUS_MARKERS


def is_answer_prompt_ambiguous(prompt_lower: str) -> bool:
    return prompt_lower in ANSWER_AMBIGUOUS_MARKERS or not prompt_lower.strip()


def classify_base_tool(
    prompt_lower: str,
    candidate_id: str | None,
    object_type: str | None,
    surface: str | None,
) -> tuple[str, str]:
    if surface == "music" or object_type == "song" or (candidate_id or "").startswith("music-"):
        return "music.search_play", "prompt_plus_candidate"
    if object_type == "route" or "route" in (candidate_id or "") or any(term in prompt_lower for term in NAVIGATION_TERMS):
        return "route.plan_navigate", "prompt_plus_candidate"
    if object_type == "contact" or (candidate_id or "").startswith("message-"):
        return "message.compose_send", "prompt_plus_candidate"
    if object_type == "searchResult" or surface == "maps" or any(term in prompt_lower for term in LOCAL_SEARCH_TERMS):
        return "search.web", "prompt_plus_candidate"
    return "answer.direct", "prompt_plus_candidate"


def search_reason_code(prompt_lower: str) -> str:
    if any(term in prompt_lower for term in ("latest", "update", "score", "weather", "hours", "ticket")):
        return "news_recency"
    if any(term in prompt_lower for term in ("definition", "what is", "why", "means")):
        return "definition"
    if any(term in prompt_lower for term in ("best", "recipe", "how to")):
        return "exploratory"
    return "factual_lookup"


def is_ambiguous_for_tool(tool: str, prompt_text: str) -> bool:
    prompt_lower = prompt_text.lower().strip()
    if tool == "music.search_play":
        return is_music_prompt_ambiguous(prompt_lower)
    if tool == "message.compose_send":
        return message_clarification_reason(prompt_text) is not None
    if tool == "route.plan_navigate":
        return is_route_prompt_ambiguous(prompt_lower)
    if tool == "search.web":
        return is_search_prompt_ambiguous(prompt_lower)
    return is_answer_prompt_ambiguous(prompt_lower)


def map_direct_slot_decision(candidate_id: str | None, direct_slot_candidate_id: str | None) -> str:
    if candidate_id is None and direct_slot_candidate_id is None:
        return "no_direct_slot"
    if candidate_id is not None and candidate_id == direct_slot_candidate_id:
        return "direct_slot"
    if candidate_id is not None:
        return "alternative"
    return "no_candidate"


def map_terminal_outcome(raw_terminal_outcome: str | None, bridge_kind: str) -> str:
    if bridge_kind == "completed_path":
        return "completion"
    if bridge_kind == "accepted_path":
        return "accept"
    if bridge_kind == "dismissed_path":
        return "dismiss"
    if raw_terminal_outcome in {"dismiss", "abandon", "completion"}:
        return raw_terminal_outcome
    return "unknown"


def map_feedback_signal(kinds: list[str]) -> str:
    if not kinds:
        return "none"
    positive = {"already_done"}
    negative = {"dismiss", "not_interested", "show_less_like_this", "not_now", "less_like_this"}
    if any(kind in positive for kind in kinds):
        return "explicit_positive"
    if any(kind in negative for kind in kinds):
        return "explicit_negative"
    return "none"


def map_return_foldback(
    execution_return_count: int,
    markers: dict,
) -> str:
    if execution_return_count == 0:
        return "no_return"
    has_context_delta = bool(
        markers.get("added_intent_tags")
        or markers.get("resolved_object_ids")
        or markers.get("dismissed_object_ids")
    )
    if has_context_delta:
        return "returned_to_chat"
    if markers.get("surface_outcomes"):
        return "execution_surface_only"
    return "unknown"


def build_row_id(replay_snapshot_id: str, bridge_kind: str, tool: str) -> str:
    tool_slug = tool.replace(".", "_")
    base = f"{replay_snapshot_id}_{bridge_kind}_{tool_slug}".lower()
    return re.sub(r"[^a-z0-9_\\-]+", "_", base)[:64]


def load_runtime_source_manifest(path: Path) -> dict:
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"runtime manifest is not a mapping: {path}")
    required = [
        "version",
        "schema",
        "baseline_artifact_version",
        "policy_version",
        "replay_export_schema_version",
        "baseline_artifact",
        "replay_snapshot_corpus",
        "runtime_export_dirs",
    ]
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"runtime manifest missing keys: {missing}")
    if manifest["schema"] != "kAir_models.runtime_round0_source/v1":
        raise ValueError(f"unsupported runtime manifest schema: {manifest['schema']}")
    if not manifest.get("runtime_export_dirs"):
        raise ValueError("runtime manifest runtime_export_dirs is empty")
    return manifest


def load_runtime_exports(export_dirs: list[str | Path]) -> list[dict]:
    records: list[dict] = []
    for raw_dir in export_dirs:
        directory = Path(raw_dir).expanduser()
        if not directory.exists():
            raise FileNotFoundError(f"runtime export directory not found: {directory}")
        for path in sorted(directory.glob("replay_session_*.json")):
            records.append({
                "path": path.resolve(),
                "export": json.loads(path.read_text(encoding="utf-8")),
            })
    return records


def check_export_policy_drift(
    export: dict,
    baseline: dict,
    manifest: dict,
    corpus_session: dict | None,
    file_name: str,
) -> list[str]:
    findings: list[str] = []
    baseline_policy = baseline.get("policyVersion")
    expected_policy = manifest["policy_version"]
    expected_schema = manifest["replay_export_schema_version"]
    if export.get("policyVersion") != expected_policy:
        findings.append(f"{file_name}: export.policyVersion={export.get('policyVersion')} expected={expected_policy}")
    if export.get("schemaVersion") != expected_schema:
        findings.append(f"{file_name}: export.schemaVersion={export.get('schemaVersion')} expected={expected_schema}")
    context = export.get("context", {})
    decision = export.get("decision", {})
    if context.get("policyVersion") != baseline_policy:
        findings.append(f"{file_name}: context.policyVersion={context.get('policyVersion')} baseline={baseline_policy}")
    if decision.get("policyVersion") != baseline_policy:
        findings.append(f"{file_name}: decision.policyVersion={decision.get('policyVersion')} baseline={baseline_policy}")
    for idx, event in enumerate(export.get("events", [])):
        if event.get("policyVersion") != baseline_policy:
            findings.append(
                f"{file_name}: event[{idx}].policyVersion={event.get('policyVersion')} baseline={baseline_policy}"
            )
    if corpus_session is not None:
        if corpus_session.get("policyVersion") != expected_policy:
            findings.append(f"{file_name}: corpus policyVersion={corpus_session.get('policyVersion')} expected={expected_policy}")
        if corpus_session.get("recommendationId") != decision.get("recommendationId"):
            findings.append(
                f"{file_name}: corpus recommendationId={corpus_session.get('recommendationId')} "
                f"decision recommendationId={decision.get('recommendationId')}"
            )
        if corpus_session.get("sessionId") != export.get("sessionId"):
            findings.append(
                f"{file_name}: corpus sessionId={corpus_session.get('sessionId')} export sessionId={export.get('sessionId')}"
            )
    return findings


def build_runtime_round0_rows(manifest_path: Path) -> tuple[list[dict], dict]:
    manifest = load_runtime_source_manifest(manifest_path)
    baseline_path = Path(manifest["baseline_artifact"]).expanduser().resolve()
    corpus_path = Path(manifest["replay_snapshot_corpus"]).expanduser().resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    exports = load_runtime_exports(manifest["runtime_export_dirs"])

    drift_findings: list[str] = []
    if baseline.get("artifactVersion") != manifest["baseline_artifact_version"]:
        drift_findings.append(
            f"baseline artifactVersion mismatch: manifest={manifest['baseline_artifact_version']} baseline={baseline.get('artifactVersion')}"
        )
    if baseline.get("policyVersion") != manifest["policy_version"]:
        drift_findings.append(
            f"baseline policyVersion mismatch: manifest={manifest['policy_version']} baseline={baseline.get('policyVersion')}"
        )
    if baseline.get("replayExportSchemaVersion") != manifest["replay_export_schema_version"]:
        drift_findings.append(
            "baseline replayExportSchemaVersion mismatch: "
            f"manifest={manifest['replay_export_schema_version']} baseline={baseline.get('replayExportSchemaVersion')}"
        )
    if corpus.get("baselineArtifactVersion") != manifest["baseline_artifact_version"]:
        drift_findings.append(
            f"runtime_replay_corpus baseline mismatch: {corpus.get('baselineArtifactVersion')}"
        )
    if corpus.get("policyVersion") != manifest["policy_version"]:
        drift_findings.append(f"runtime_replay_corpus policy mismatch: {corpus.get('policyVersion')}")
    if corpus.get("replayExportSchemaVersion") != manifest["replay_export_schema_version"]:
        drift_findings.append(
            f"runtime_replay_corpus replayExportSchemaVersion mismatch: {corpus.get('replayExportSchemaVersion')}"
        )

    corpus_sessions = {session["fileName"]: session for session in corpus.get("sessions", [])}
    rows: list[dict] = []
    trace_entries: list[dict] = []
    rows_per_export: Counter[str] = Counter()

    for record in exports:
        path: Path = record["path"]
        export = record["export"]
        corpus_session = corpus_sessions.get(path.name)
        if corpus_session is None:
            drift_findings.append(f"{path.name}: missing from runtime_replay_corpus")
        drift_findings.extend(
            check_export_policy_drift(
                export=export,
                baseline=baseline,
                manifest=manifest,
                corpus_session=corpus_session,
                file_name=path.name,
            )
        )

        projected_rows = project_export_rows(
            export=export,
            export_path=path,
            replay_snapshot_id=path.stem,
            manifest_path=manifest_path.resolve(),
            manifest=manifest,
            baseline=baseline,
        )
        for row in projected_rows:
            rows.append(row)
            rows_per_export[path.name] += 1
            bridge = row["runtime_bridge"]
            trace_entries.append({
                "runtime_session_id": bridge["runtime_session_id"],
                "exported_session_file": bridge["exported_session_file"],
                "replay_snapshot_id": bridge["replay_snapshot_id"],
                "recommendation_id": bridge["recommendation_id"],
                "row_id": row["id"],
                "bridge_kind": bridge["bridge_kind"],
                "split": None,
                "baseline_artifact_version": bridge["baseline_artifact_version"],
                "runtime_policy_version": bridge["runtime_policy_version"],
                "context_policy_version": bridge["context_policy_version"],
                "decision_policy_version": bridge["decision_policy_version"],
                "terminal_outcome": bridge["terminal_outcome"],
                "candidate_id": bridge["candidate_id"],
                "direct_slot_candidate_id": bridge["direct_slot_candidate_id"],
                "alternatives": bridge["alternatives"],
                "accepted_candidate_ids": bridge["accepted_candidate_ids"],
                "completed_candidate_ids": bridge["completed_candidate_ids"],
                "dismissed_candidate_ids": bridge["dismissed_candidate_ids"],
                "feedback_kinds": bridge["feedback_kinds"],
                "execution_return_foldback_markers": bridge["execution_return_foldback_markers"],
            })

    if drift_findings:
        raise ValueError("runtime export drift detected:\n - " + "\n - ".join(drift_findings))

    ledger = {
        "version": 1,
        "schema": "kAir_models.runtime_round0_trace/v1",
        "generated_from_manifest": str(manifest_path.resolve()),
        "baseline_artifact_version": manifest["baseline_artifact_version"],
        "policy_version": manifest["policy_version"],
        "replay_export_schema_version": manifest["replay_export_schema_version"],
        "source": "runtime_exported_sessions",
        "runtime_export_dirs": [str(Path(p).expanduser().resolve()) for p in manifest["runtime_export_dirs"]],
        "baseline_artifact": str(baseline_path),
        "replay_snapshot_corpus": str(corpus_path),
        "export_count": len(exports),
        "row_count": len(rows),
        "rows_per_export": dict(rows_per_export),
        "mappings": trace_entries,
    }
    return rows, ledger


def project_export_rows(
    export: dict,
    export_path: Path,
    replay_snapshot_id: str,
    manifest_path: Path,
    manifest: dict,
    baseline: dict,
) -> list[dict]:
    prompt = (export.get("context", {}).get("prompt") or "").strip()
    decision = export.get("decision", {})
    direct_candidate = decision.get("directSlotCandidateId")
    ranked = ensure_list_str(decision.get("rankedCandidateIds"))
    alternatives = ensure_list_str(decision.get("alternativeCandidateIds"))
    accepted = extract_candidate_ids(export, event_type="accept")
    completed = extract_candidate_ids(export, event_type="completion")
    dismissed = extract_candidate_ids(export, event_type="dismiss")

    rows: list[dict] = []
    direct_row = build_runtime_row(
        export=export,
        export_path=export_path,
        replay_snapshot_id=replay_snapshot_id,
        manifest_path=manifest_path,
        baseline=baseline,
        bridge_kind="decision_direct",
        candidate_id=direct_candidate,
        candidate_rank=index_in_list(direct_candidate, ranked),
        seed_text=prompt or EMPTY_PROMPT_PLACEHOLDER,
        alternatives=alternatives,
        accepted=accepted,
        completed=completed,
        dismissed=dismissed,
    )
    if direct_row is not None:
        rows.append(direct_row)

    for bridge_kind, candidate_ids in (
        ("accepted_path", accepted),
        ("completed_path", completed),
        ("dismissed_path", dismissed),
    ):
        for candidate_id in candidate_ids:
            row = build_runtime_row(
                export=export,
                export_path=export_path,
                replay_snapshot_id=replay_snapshot_id,
                manifest_path=manifest_path,
                baseline=baseline,
                bridge_kind=bridge_kind,
                candidate_id=candidate_id,
                candidate_rank=index_in_list(candidate_id, ranked),
                seed_text=prompt or humanize_candidate_id(candidate_id),
                alternatives=alternatives,
                accepted=accepted,
                completed=completed,
                dismissed=dismissed,
            )
            if row is not None:
                rows.append(row)
    return rows


def build_runtime_row(
    export: dict,
    export_path: Path,
    replay_snapshot_id: str,
    manifest_path: Path,
    baseline: dict,
    bridge_kind: str,
    candidate_id: str | None,
    candidate_rank: int | None,
    seed_text: str,
    alternatives: list[str],
    accepted: list[str],
    completed: list[str],
    dismissed: list[str],
) -> dict | None:
    if bridge_kind not in BRIDGE_KINDS:
        raise ValueError(f"unsupported bridge_kind={bridge_kind}")

    context = export.get("context", {})
    decision = export.get("decision", {})
    meta = candidate_metadata(export, candidate_id)
    projection = project_candidate_to_round0_label(
        prompt=(context.get("prompt") or "").strip(),
        seed_text=seed_text,
        bridge_kind=bridge_kind,
        candidate_id=candidate_id,
        object_type=meta["object_type"],
        surface=meta["surface"],
        direct_candidate_id=decision.get("directSlotCandidateId"),
        suppression_reasons=ensure_list_str(decision.get("suppressionReasons")),
    )
    if projection is None:
        return None

    row_id = build_row_id(replay_snapshot_id=replay_snapshot_id, bridge_kind=bridge_kind, tool=projection["label"]["tool"])
    utterance = projection["utterance"]
    raw_terminal_outcome = terminal_outcome(export)
    mapped_terminal_outcome = map_terminal_outcome(raw_terminal_outcome, bridge_kind)
    feedback_signal = map_feedback_signal(feedback_kinds(export))
    foldback = foldback_markers(export)
    return_foldback = map_return_foldback(len(export.get("executionReturns", [])), foldback)
    prompt_requires_clarification = is_ambiguous_for_tool(
        projection["label"]["tool"],
        (context.get("prompt") or "").strip(),
    )
    runtime_bridge = {
        "baseline_artifact_version": baseline["artifactVersion"],
        "runtime_policy_version": export.get("policyVersion"),
        "context_policy_version": context.get("policyVersion"),
        "decision_policy_version": decision.get("policyVersion"),
        "replay_export_schema_version": export.get("schemaVersion"),
        "source_manifest": str(manifest_path),
        "source_directory": str(export_path.parent),
        "exported_session_file": export_path.name,
        "runtime_session_id": export.get("sessionId"),
        "replay_snapshot_id": replay_snapshot_id,
        "recommendation_id": decision.get("recommendationId"),
        "bridge_kind": bridge_kind,
        "projection_basis": projection["projection_basis"],
        "candidate_id": candidate_id,
        "candidate_rank": candidate_rank,
        "runtime_object_type": meta["object_type"],
        "runtime_execution_surface": meta["surface"],
        "source_prompt": (context.get("prompt") or ""),
        "direct_slot_candidate_id": decision.get("directSlotCandidateId"),
        "direct_slot_projected_tool": projection["direct_slot_projected_tool"],
        "direct_slot_decision": map_direct_slot_decision(candidate_id, decision.get("directSlotCandidateId")),
        "alternatives": alternatives,
        "terminal_outcome": raw_terminal_outcome,
        "mapped_terminal_outcome": mapped_terminal_outcome,
        "accepted_candidate_ids": accepted,
        "completed_candidate_ids": completed,
        "dismissed_candidate_ids": dismissed,
        "feedback_kinds": feedback_kinds(export),
        "mapped_feedback_signal": feedback_signal,
        "execution_return_count": len(export.get("executionReturns", [])),
        "execution_return_foldback_markers": foldback,
        "mapped_return_foldback": return_foldback,
        "clarification_resolved": bool(
            bridge_kind in {"accepted_path", "completed_path"} and prompt_requires_clarification
        ),
    }
    return {
        "id": row_id,
        "source": RUNTIME_SOURCE_LABEL,
        "language": infer_language_tag(utterance),
        "utterance": utterance,
        "context": {
            "recent_behavior": summarize_recent_behavior(context.get("recentBehavior", [])),
            "active_surface": context.get("activeSurface") or "chat",
            "daypart": context.get("daypart"),
            "location_state": context.get("locationState"),
            "motion_context": context.get("motionContext"),
            "thread_depth": int(context.get("threadDepth") or 0),
            "long_term_tags": ensure_list_str(context.get("longTermTags")),
        },
        "label": projection["label"],
        "provenance": {
            "generator": "build_runtime_round0.runtime_exports",
            "generator_version": "0.1.0",
            "shard": f"runtime/{baseline['artifactVersion']}",
            "baseline_artifact_version": baseline["artifactVersion"],
            "runtime_policy_version": export.get("policyVersion"),
            "replay_export_schema_version": export.get("schemaVersion"),
            "source_manifest": str(manifest_path),
            "runtime_export_file": export_path.name,
            "bridge_kind": bridge_kind,
        },
        "runtime_bridge": runtime_bridge,
    }


def project_candidate_to_round0_label(
    prompt: str,
    seed_text: str,
    bridge_kind: str,
    candidate_id: str | None,
    object_type: str | None,
    surface: str | None,
    direct_candidate_id: str | None,
    suppression_reasons: list[str],
) -> dict | None:
    prompt_text = prompt.strip()
    prompt_lower = prompt_text.lower()
    utterance = seed_text or prompt_text or EMPTY_PROMPT_PLACEHOLDER
    direct_same = candidate_id == direct_candidate_id
    tool, projection_basis = classify_base_tool(
        prompt_lower=prompt_lower,
        candidate_id=candidate_id,
        object_type=object_type,
        surface=surface,
    )

    if bridge_kind == "decision_direct" and not prompt_text:
        label = {
            "tool": "answer.direct",
            "args": {"response_text": "Could you tell me what you want to do?"},
            "needs_clarification": True,
            "clarification_question": "What should I help with next?",
            "confidence": 0.41,
            "reason_code": "context_insufficient",
        }
        return {
            "utterance": EMPTY_PROMPT_PLACEHOLDER,
            "label": label,
            "projection_basis": "empty_prompt_placeholder",
            "direct_slot_projected_tool": tool,
        }

    if tool == "music.search_play":
        ambiguous = bridge_kind == "decision_direct" and is_music_prompt_ambiguous(prompt_lower)
        query, basis = projection_seed_query(prompt=prompt_text or seed_text, candidate_id=candidate_id)
        label = {
            "tool": "music.search_play",
            "args": dict(default_args("music.search_play"), query=None if ambiguous else query, play_now=(bridge_kind == "completed_path")),
            "needs_clarification": ambiguous,
            "clarification_question": "What should I play?" if ambiguous else None,
            "confidence": 0.49 if ambiguous else (0.84 if bridge_kind != "decision_direct" else 0.76),
            "reason_code": "resume_or_continue" if ambiguous else "playback_intent",
        }
        return {
            "utterance": utterance,
            "label": label,
            "projection_basis": basis,
            "direct_slot_projected_tool": tool,
        }

    if tool == "message.compose_send":
        recipient, body = extract_message_fields(prompt_text or seed_text)
        clarify_reason = message_clarification_reason(prompt_text or seed_text) if bridge_kind == "decision_direct" else None
        if recipient is None and bridge_kind != "decision_direct":
            recipient = fallback_entity_label(candidate_id, "resolved contact")
        if body is None and bridge_kind != "decision_direct":
            body = "Follow up from runtime session"
        label = {
            "tool": "message.compose_send",
            "args": dict(
                default_args("message.compose_send"),
                recipient=recipient,
                message_body=body or "",
                send_now=(bridge_kind == "completed_path"),
            ),
            "needs_clarification": clarify_reason is not None,
            "clarification_question": (
                "Who should receive the message?"
                if clarify_reason in {"missing_recipient", "ambiguous_recipient"}
                else "What should the message say?"
                if clarify_reason == "missing_body"
                else None
            ),
            "confidence": 0.46 if clarify_reason else (0.84 if bridge_kind != "decision_direct" else 0.78),
            "reason_code": clarify_reason or ("delayed_send" if bridge_kind == "dismissed_path" else "direct_send"),
        }
        return {
            "utterance": utterance,
            "label": label,
            "projection_basis": projection_basis,
            "direct_slot_projected_tool": tool,
        }

    if tool == "route.plan_navigate":
        ambiguous = bridge_kind == "decision_direct" and is_route_prompt_ambiguous(prompt_lower)
        destination_seed, basis = projection_seed_query(prompt=prompt_text or seed_text, candidate_id=candidate_id)
        reason = "missing_destination" if ambiguous else (
            "alternative_route" if bridge_kind in {"accepted_path", "completed_path"} and not direct_same else "direct_navigate"
        )
        label = {
            "tool": "route.plan_navigate",
            "args": dict(
                default_args("route.plan_navigate"),
                destination=None if ambiguous else normalize_destination(destination_seed),
                navigate_now=(bridge_kind == "completed_path"),
            ),
            "needs_clarification": ambiguous,
            "clarification_question": "Where should I navigate?" if ambiguous else None,
            "confidence": 0.47 if ambiguous else (0.84 if bridge_kind != "decision_direct" else 0.72),
            "reason_code": reason,
        }
        return {
            "utterance": utterance,
            "label": label,
            "projection_basis": basis,
            "direct_slot_projected_tool": tool,
        }

    if tool == "search.web":
        ambiguous = bridge_kind == "decision_direct" and (
            is_search_prompt_ambiguous(prompt_lower) or "multi_object_ambiguity" in suppression_reasons
        )
        query, basis = projection_seed_query(prompt=prompt_text or seed_text, candidate_id=candidate_id)
        label = {
            "tool": "search.web",
            "args": dict(default_args("search.web"), query="" if ambiguous else query, count=5),
            "needs_clarification": ambiguous,
            "clarification_question": "What should I search for?" if ambiguous else None,
            "confidence": 0.48 if ambiguous else (0.86 if bridge_kind != "decision_direct" else 0.78),
            "reason_code": "exploratory" if ambiguous else search_reason_code(prompt_lower),
        }
        return {
            "utterance": utterance,
            "label": label,
            "projection_basis": basis,
            "direct_slot_projected_tool": tool,
        }

    ambiguous = bridge_kind == "decision_direct" and is_answer_prompt_ambiguous(prompt_lower)
    label = {
        "tool": "answer.direct",
        "args": {
            "response_text": (
                "Could you clarify what you want to do next?"
                if ambiguous
                else "Runtime-derived answer placeholder"
            )
        },
        "needs_clarification": ambiguous,
        "clarification_question": "What should I help with next?" if ambiguous else None,
        "confidence": 0.39 if ambiguous else 0.74,
        "reason_code": "low_confidence_clarify" if ambiguous else "meta_app_question",
    }
    return {
        "utterance": utterance,
        "label": label,
        "projection_basis": projection_basis if prompt_text else "empty_prompt_placeholder",
        "direct_slot_projected_tool": tool,
    }

import json

def canonical_output_adapter(raw_text: str) -> tuple[dict, list[str]]:
    violations = []
    
    text = raw_text.strip()
    if text.startswith("```json"): text = text[7:]
    if text.startswith("```"): text = text[3:]
    if text.endswith("```"): text = text[:-3]
    text = text.strip()
    
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        violations.append("invalid_json")
        # Give a fallback to pass schema
        return {"tool": "search.web", "args": {"query": "", "recency": "all_time", "count": 1}, "needs_clarification": False, "clarification_question": None, "confidence": 0.5, "reason_code": "exploratory"}, violations

    if "arguments" in obj:
        obj["args"] = obj.pop("arguments")
        violations.append("used_arguments_instead_of_args")
    if "args" not in obj:
        obj["args"] = {}

    tool = obj.get("tool", "")
    if tool not in ["music.search_play", "message.compose_send", "route.plan_navigate", "search.web", "answer.direct"]:
        tool = "search.web"
        obj["tool"] = tool
        violations.append("invalid_tool")

    if tool == "message.compose_send":
        args = obj.get("args", {})
        if "message" in args:
            args["message_body"] = args.pop("message")
            violations.append("used_message_instead_of_message_body")
        if "send_now" not in args:
            args["send_now"] = False
            violations.append("missing_send_now")
        allowed_keys = {"recipient", "message_body", "send_now"}
        extra_keys = set(args.keys()) - allowed_keys
        if extra_keys:
            violations.append(f"extra_keys_in_message:{','.join(extra_keys)}")
            for k in extra_keys:
                del args[k]
                
    elif tool == "music.search_play":
        args = obj.get("args", {})
        allowed_keys = {"query", "mood", "genre", "artist", "activity", "play_now"}
        for k in list(args.keys()):
            if k not in allowed_keys:
                del args[k]
                
    elif tool == "route.plan_navigate":
        args = obj.get("args", {})
        allowed_keys = {"destination", "mode", "depart_time", "avoid", "navigate_now"}
        for k in list(args.keys()):
            if k not in allowed_keys:
                del args[k]
                
    elif tool == "search.web":
        args = obj.get("args", {})
        allowed_keys = {"query", "recency", "count"}
        for k in list(args.keys()):
            if k not in allowed_keys:
                del args[k]
                
    elif tool == "answer.direct":
        args = obj.get("args", {})
        allowed_keys = {"response_text"}
        for k in list(args.keys()):
            if k not in allowed_keys:
                del args[k]

    # Check reason code
    reason = obj.get("reason_code", "")
    valid_reasons = {
        "music.search_play": ["playback_intent", "mood_request", "artist_request", "genre_request", "activity_soundtrack", "resume_or_continue", "low_confidence_clarify", "tied_top_two", "context_insufficient"],
        "message.compose_send": ["direct_send", "missing_recipient", "missing_body", "ambiguous_recipient", "delayed_send", "low_confidence_clarify", "tied_top_two", "context_insufficient"],
        "route.plan_navigate": ["direct_navigate", "missing_destination", "mode_change", "schedule_navigate", "alternative_route", "low_confidence_clarify", "tied_top_two", "context_insufficient"],
        "search.web": ["factual_lookup", "news_recency", "exploratory", "definition", "low_confidence_clarify", "tied_top_two", "context_insufficient"],
        "answer.direct": ["small_talk", "already_known", "meta_app_question", "out_of_scope_acknowledged", "low_confidence_clarify", "tied_top_two", "context_insufficient"]
    }
    
    if reason not in valid_reasons[tool]:
        violations.append(f"invalid_reason_code_{reason}")
        obj["reason_code"] = valid_reasons[tool][0]

    if "needs_clarification" not in obj:
        obj["needs_clarification"] = False
    
    if obj["needs_clarification"] and not obj.get("clarification_question"):
        obj["clarification_question"] = "Can you clarify?"
    elif not obj["needs_clarification"]:
        obj["clarification_question"] = None

    if "confidence" not in obj:
        obj["confidence"] = 0.5
    else:
        try:
            obj["confidence"] = float(obj["confidence"])
        except:
            obj["confidence"] = 0.5

    return obj, violations


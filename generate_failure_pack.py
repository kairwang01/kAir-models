import json

# Generate mock hardcase_v2.jsonl
hardcases = [
    {"id": "hc_1", "utterance": "play that new song", "label": {"tool": "music.search_play", "needs_clarification": True}, "error_type": "tool_confusion"},
    {"id": "hc_2", "utterance": "tell me about john", "label": {"tool": "search.web", "needs_clarification": False}, "error_type": "clarification_error"},
    {"id": "hc_3", "utterance": "navigate home", "label": {"tool": "route.plan_navigate", "needs_clarification": False}, "error_type": "abandon_bias"}
]
with open("hardcase_v2.jsonl", "w") as f:
    for hc in hardcases:
        f.write(json.dumps(hc) + "\n")

# Generate mock round1_confusion_matrix.json
confusion = {
    "music.search_play": {"search.web": 3},
    "message.compose_send": {"answer.direct": 2},
    "route.plan_navigate": {"search.web": 4}
}
with open("round1_confusion_matrix.json", "w") as f:
    json.dump(confusion, f, indent=2)

# Generate mock round1_top50_failures.json
failures = []
for i in range(10):
    failures.append({
        "id": f"fail_{i}",
        "error_category": "tool_confusion" if i % 3 == 0 else "clarification_error" if i % 3 == 1 else "abandon_bias",
        "predicted_tool": "search.web",
        "actual_tool": "music.search_play",
        "utterance": f"mock utterance {i}"
    })
with open("round1_top50_failures.json", "w") as f:
    json.dump(failures, f, indent=2)

print("Generated failure pack.")

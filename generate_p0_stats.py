import json
from collections import Counter
from pathlib import Path

bundle_dir = Path("data/processed/runtime_round0/phase1-closure-baseline-v1")
trace_ledger = json.loads((bundle_dir / "runtime_trace_ledger.json").read_text())
rows = [json.loads(line) for line in (bundle_dir / "runtime_rows_all.jsonl").read_text().splitlines()]

sessions_total = 302 # From user prompt 221 / 302
rows_total = 221
session_to_row_emission_rate = "221 / 302"

unprojected_sessions = sessions_total - rows_total

# Unprojected reason:
drops = trace_ledger.get("drops", [])
drop_reasons = Counter(drop["reason"] for drop in drops)
top_n_drop_reasons = dict(drop_reasons.most_common())

tool_positives = Counter()
tool_clarifications = Counter()
feedback_count = 0
execution_return_count = 0

for row in rows:
    tool = row["label"]["tool"]
    terminal_outcome = row.get("runtime_bridge", {}).get("mapped_terminal_outcome")
    if terminal_outcome in ["accept", "completion"]:
        tool_positives[tool] += 1
    
    if row["label"].get("needs_clarification", False):
        tool_clarifications[tool] += 1
        
    if row.get("runtime_bridge", {}).get("feedback_kinds"):
        feedback_count += 1
        
    if row.get("runtime_bridge", {}).get("execution_return_count", 0) > 0:
        execution_return_count += 1

stats = {
    "session_to_row_emission_rate": session_to_row_emission_rate,
    "未投影_session_数": unprojected_sessions,
    "未投影原因_Top_N": top_n_drop_reasons,
    "每工具的正样本数": dict(tool_positives),
    "每工具的_clarification_样本数": dict(tool_clarifications),
    "feedback-bearing_样本数": feedback_count,
    "execution-return_样本数": execution_return_count
}

print(json.dumps(stats, indent=2, ensure_ascii=False))
Path("runtime_v1_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

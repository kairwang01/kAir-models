"""Per-row sample weight for runtime_enriched_v1 rows.

Schema source-of-truth: configs/training/round_01_runtime_weights.yaml.
The frozen Round-1 weight map is duplicated here as code-level defaults so a
trainer can run without re-reading the yaml — but the yaml is authoritative;
any change must update both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Frozen Round-1 defaults (mirror of configs/training/round_01_runtime_weights.yaml).
TERMINAL_OUTCOME_WEIGHT: dict[str, float] = {
    "completion": 3.0,
    "accept":     3.0,
    "dismiss":    1.5,
    "abandon":    0.5,
}
FEEDBACK_MULTIPLIER: float = 1.5
EXECUTION_RETURN_MULTIPLIER: float = 1.5
CAP: float = 4.0
DEFAULT_BASE_WEIGHT: float = 1.0


@dataclass(frozen=True)
class WeightBreakdown:
    """Trace of how a row's final weight was computed (used in train_log.jsonl)."""
    base: float
    feedback_applied: bool
    execution_return_applied: bool
    pre_cap: float
    final: float


def compute_runtime_row_weight(row: dict[str, Any]) -> WeightBreakdown:
    """Compute the sample weight for one runtime_enriched_v1 row.

    Synthetic rows (no `runtime_bridge`) should NOT be passed here — the trainer
    assigns them weight 1.0 directly.
    """
    bridge = row.get("runtime_bridge") or {}
    outcome = bridge.get("mapped_terminal_outcome") or ""
    base = TERMINAL_OUTCOME_WEIGHT.get(outcome, DEFAULT_BASE_WEIGHT)

    fb_signal = bridge.get("mapped_feedback_signal") or "none"
    feedback_applied = fb_signal != "none"

    er_count = int(bridge.get("execution_return_count") or 0)
    foldback = bridge.get("mapped_return_foldback") or "no_return"
    execution_return_applied = (er_count > 0) or (foldback != "no_return")

    w = base
    if feedback_applied:
        w *= FEEDBACK_MULTIPLIER
    if execution_return_applied:
        w *= EXECUTION_RETURN_MULTIPLIER
    pre_cap = w
    final = min(w, CAP)
    return WeightBreakdown(
        base=base,
        feedback_applied=feedback_applied,
        execution_return_applied=execution_return_applied,
        pre_cap=pre_cap,
        final=final,
    )


__all__ = [
    "TERMINAL_OUTCOME_WEIGHT",
    "FEEDBACK_MULTIPLIER",
    "EXECUTION_RETURN_MULTIPLIER",
    "CAP",
    "DEFAULT_BASE_WEIGHT",
    "WeightBreakdown",
    "compute_runtime_row_weight",
]

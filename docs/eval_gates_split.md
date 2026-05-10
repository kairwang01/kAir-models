# Evaluation Gates — Doctrine Split

**One-page reference. Read before invoking ANY gate against the BASE model or against a fine-tuned candidate.**

## The two questions are different

| question | gate that answers it | who is being judged |
|---|---|---|
| Is the BASE a reliable comparison anchor? | `configs/eval/baseline_readiness_gate.yaml` | the **anchor** (BASE) |
| May this fine-tuned candidate be promoted? | `configs/eval/candidate_promotion_gate.yaml` | the **candidate** (Round-N model) |

These two questions live in two separate yamls because they apply to two different objects under two different burdens of proof. Mixing them once nearly cost us a release.

## The category error this split prevents

Without the split, the natural temptation is:

> *"`base_gate_report.json` says verdict=FAIL, so Round 1 is blocked."*

That sentence is wrong. The BASE was never expected to clear the candidate-style absolute thresholds. **It is the lift target.** Reading a BASE failure as a release blocker treats the BASE as if it were a candidate, which it is not.

## What each gate enforces

### Baseline Readiness Gate — `baseline_readiness_gate.yaml`

Anchor integrity. Seven binary conditions, all must hold:

1. `schema_lock_manifest_exists` — the freeze manifest is on disk with hashes for all 8 frozen components.
2. `smoke_schema_lock_100` — the 100-sample stratified smoke is 100/100 schema_locked, 0 extra fields.
3. `prediction_dumps_complete` — dev (400) + test (400) + runtime_replay (221) dumps are present, every row carries the 12 P1 surface fields.
4. `metrics_raw_recomputable` — `base_metrics_raw.json` is on disk; `mock=false` in `base_gate_report.json`.
5. `integrity_audit_not_repair_heavy` — independent audit concludes "NOT repair-heavy / NOT unreliable".
6. `message_compose_send_frozen_keys_100` — frozen-arg-key fingerprint holds across the wide distribution.
7. `runtime_replay_dump_complete` — runtime replay decoded under the same frozen pipeline, repair_flags preserved.

A FAIL on this gate means the *measurement apparatus* is broken — fix the apparatus before training. It does NOT mean the model is bad.

### Candidate Promotion Gate — `candidate_promotion_gate.yaml`

Absolute quality, identical thresholds to the project's canonical `offline_gate.yaml`:

| metric | bound | source |
|---|---|---|
| `json_validity` | ≥ 0.99 | router |
| `tool_accuracy` | ≥ 0.80 | router |
| `per_tool_macro_f1` | ≥ 0.70 | router |
| `clarification_precision` | ≥ 0.70 | router |
| `clarification_recall` | ≥ 0.65 | router |
| `ece` | ≤ 0.15 | calibration |

A FAIL here means a *candidate* is not ready for promotion. The candidate stays where it is. **It does not retroactively block prior baseline release.**

## The rule, stated three ways

> **Baseline fail does not block training. Candidate fail does not allow promotion.**

> If the gate is asking "is the anchor good enough to compare against?", use the readiness gate. If it is asking "is the new policy good enough to ship to the next round?", use the promotion gate. Never use the promotion gate to gate baseline release.

> The BASE failing absolute thresholds is the *reason* we are training, not a *reason to stop* training.

## Read order on disk

If you are auditing a release decision, read in this order:

1. [configs/eval/baseline_readiness_gate.yaml](../configs/eval/baseline_readiness_gate.yaml) — the rules for anchor approval.
2. [artifacts/reports/base/baseline_readiness_report.json](../artifacts/reports/base/baseline_readiness_report.json) — the verdict against those rules (PASS / FAIL).
3. [artifacts/reports/base/round_1_release_note.md](../artifacts/reports/base/round_1_release_note.md) — the human-readable release note with per-condition evidence.
4. [configs/eval/candidate_promotion_gate.yaml](../configs/eval/candidate_promotion_gate.yaml) — the rules for next-round candidate admission (irrelevant to release; relevant after Round 1 finishes training).

## Things this split does NOT do

- It does not lower any threshold in `candidate_promotion_gate.yaml`.
- It does not rewrite `base_gate_report.json` from FAIL to PASS — that report is correct as a measurement of the BASE under candidate-style absolute thresholds, and it stays as-is on disk.
- It does not re-run baseline metrics under more lenient rules.
- It does not modify the frozen prompt, adapter, decoder, or contracts. The eight SHA-256 hashes in `base_schema_lock_manifest.json` remain valid.

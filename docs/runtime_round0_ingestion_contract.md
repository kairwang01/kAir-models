# Runtime Round-0 Ingestion Contract

This contract defines how persisted `ReplayExportedSession` files from the kAir
runtime loop enter the round-0 data pipeline.

## Source of Truth

- Runtime baseline artifact:
  [`configs/runtime/phase1_closure_runtime_round0.yaml`](/Users/kair/Projects/kAir_models/configs/runtime/phase1_closure_runtime_round0.yaml)
- Frozen runtime baseline JSON:
  [`../kAir/Contracts/runtime-replay-artifacts/matching_kernel_baseline.json`](/Users/kair/Projects/kAir/Contracts/runtime-replay-artifacts/matching_kernel_baseline.json)
- Frozen replay snapshot corpus:
  [`../kAir/Contracts/runtime-replay-artifacts/runtime_replay_corpus.json`](/Users/kair/Projects/kAir/Contracts/runtime-replay-artifacts/runtime_replay_corpus.json)
- Persisted runtime exports:
  `ReplaySessions/replay_session_*.json`

## Drift Rules

Build must fail if any of these drift:

- `baseline_artifact_version`
- `policy_version`
- `replay_export_schema_version`
- `export.policyVersion`
- `export.context.policyVersion`
- `export.decision.policyVersion`
- `event.policyVersion`

## Projection Rules

- `decision_direct` row:
  Project the runtime direct-slot recommendation into the round-0 tool space.
- `accepted_path` row:
  Project each accepted runtime candidate into the round-0 tool space.
- `completed_path` row:
  Project each completed runtime candidate into the round-0 tool space.
- `dismissed_path` row:
  Project each dismissed runtime candidate into the round-0 tool space.

Each projected row must preserve the runtime evidence in `runtime_bridge`, including:

- direct-slot candidate
- alternatives
- terminal outcome
- feedback kinds
- execution-return foldback markers
- runtime session id
- replay snapshot id
- recommendation id
- policy/baseline provenance

## Traceability

The machine-readable trace ledger must map:

1. exported runtime session file
2. replay snapshot id
3. round-0 row id
4. split assignment

No row is considered runtime-derived unless that chain is intact.

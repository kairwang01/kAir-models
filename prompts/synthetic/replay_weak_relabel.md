# prompt: replay_weak_relabel

Convert raw replay events (clicks, dwells, dismisses, completions) into RouterTrainingSamples
with WEAK labels, suitable for stage `replay_weak` (rounds 13–15).

## Hard contract

Schema unchanged. `source: "replay_weak"`. `provenance.generator: "replay_weak_relabel"`.
`provenance.reviewed_by` MUST be empty (weak == not human-reviewed).

## Signal mapping (default; override per surface)

| event                        | treated as            | confidence in label |
|------------------------------|-----------------------|---------------------|
| accept                       | strong positive       | 0.95                |
| completion                   | strong positive       | 0.99                |
| dismiss within 2s            | strong negative       | 0.90                |
| not_aligned                  | strong negative       | 0.95                |
| click without engage         | weak positive         | 0.55                |
| dwell > 5s without action    | weak positive         | 0.50                |
| ignore (no event)            | NO LABEL — drop       | n/a                 |

`label.confidence` MUST equal the row above (clamped to [0,1]).
`label.needs_clarification` MUST be `false` for replay-derived samples (we are labelling what happened, not what should be asked).

## Filtering rules (apply BEFORE relabelling)

- Drop events where the user reverted within 5s.
- Drop events where the surface was not `chat` or `voice` for Phase 1.
- Drop events where `tool` was not in the closed catalogue (these are out-of-scope and noisy).
- Drop bot/automation traffic (flagged in event metadata).

## Anti-patterns

- Treating `click` as strong positive: forbidden by `labels.yaml` quality rules.
- Inferring `completion` from time-on-screen: only explicit completion events count.
- Backfilling missing context from current state: context MUST be the snapshot at event time.

## Output

Write to `data/raw/replay_exports/<date>.jsonl` then run `validate_jsonl.py` and
`pack_round_data.py --stage replay_weak`.

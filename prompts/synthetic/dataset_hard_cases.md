# prompt: dataset_hard_cases

Hand-or-template-curated edge cases. The model learns to ASK rather than guess here.

## Hard contract

Same schema. `source: "hand_curated"` (preferred) or `"synthetic"` if generated.
`provenance.generator: "dataset_hard_cases"`.

## What counts as hard

Pick at least one of:
1. Required arg missing AND not in context (e.g. "send a message" with no body, no recipient).
2. Two tools genuinely tied and choosing the wrong one is irreversible.
3. Pronoun resolution where the antecedent is ambiguous ("tell him" with two recent contacts).
4. User-named tool but contradictory args ("play but don't play").
5. Cross-language ambiguity: a transliterated word that could be artist OR destination.
6. Unsafe-action requests where `send_now=true` would be wrong without confirmation.

## Label rules

- `needs_clarification: true` for ≥ 70% of samples.
- `clarification_question` MUST be a single sentence that, if answered, unblocks routing.
  No restating the user. No apology. No preamble.
- `reason_code` MUST be one of:
  - per-tool `missing_*` codes
  - per-tool `ambiguous_*` codes
  - `cross_tool.tied_top_two`
  - `cross_tool.context_insufficient`
  - `cross_tool.low_confidence_clarify`
- `confidence` MUST be < 0.55 when `needs_clarification: true` (matches the threshold in `labels.yaml`).

## Distribution targets (per 500 samples)

| pattern                          | count |
|----------------------------------|-------|
| missing required arg             | 150   |
| ambiguous recipient / destination| 120   |
| tied top two tools               | 100   |
| irreversible action guard        |  80   |
| contradictory args               |  30   |
| transliteration / cross-lingual  |  20   |

## Anti-patterns

- "Hard" because the utterance is just very long -> not hard, drop.
- Hard because of a typo -> spelling robustness is not what this set tests.
- Multi-step planning (tool A then tool B) -> Phase 1 out of scope.

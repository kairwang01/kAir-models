# prompt: replay_curated_calibration

Human-reviewed slice of replay used in stage `replay_curated_calibration` (rounds 16–18).
This is the only stage that influences final confidence calibration and the V3 release gate.

## Hard contract

Schema unchanged. `source: "replay_curated"`. `provenance.reviewed_by` REQUIRED.
`provenance.reviewed_at` REQUIRED (ISO-8601 UTC).

## Reviewer rules

For each candidate sample (raw event from replay):
1. Read the utterance + context EXACTLY as captured at event time.
2. Decide independently which tool you would invoke and with what args.
3. If your decision matches what the production system did AND the user accepted/completed:
   label `accept` with `confidence: 0.97`.
4. If your decision differs OR the user dismissed:
   label what YOU would do, with `confidence: 0.85` and `reason_code` reflecting why.
5. If the utterance is genuinely ambiguous:
   set `needs_clarification: true`, write a single-sentence question, set `confidence: 0.50`.

## Calibration purpose

Round 18 gates include `ece_max: 0.06`. Curated labels with truthful confidence are the
only thing that lets calibration converge. Do NOT round confidences to .9 / .8 / .7 just because
they are easier to type.

## Volume target

Aim for 1500–3000 curated samples before Round 16 starts. Sub-1000 is insufficient for
calibration to be measurable.

## Anti-patterns

- "Reviewing" by skimming the utterance only and ignoring context.
- Always agreeing with the production system to inflate accept counts.
- Always flagging clarify because the utterance "feels" short.

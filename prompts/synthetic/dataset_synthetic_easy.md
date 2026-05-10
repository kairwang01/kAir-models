# prompt: dataset_synthetic_easy

Generate cleanly-phrased, single-intent utterances that map unambiguously to ONE tool from
`configs/global/tools.yaml`, with all required args resolvable from the utterance + context.

## Hard contract

Output a JSONL stream where every line conforms to `data/schemas/router_sample.schema.json`.
Required fields: `id`, `utterance`, `context`, `label`.
Set `source: "synthetic"` and `provenance.generator: "dataset_synthetic_easy"`.

## Easy means

- Exactly one plausible tool. Never ambiguous between two tools.
- All required args present in the utterance OR derivable from `context` (recent_behavior, daypart, location_state, motion_context).
- `needs_clarification: false` for ≥ 90% of samples.
- `confidence: 0.85 – 0.99` for routed samples (no clarify).
- `clarification_question: null` whenever `needs_clarification: false`.
- `reason_code` MUST come from the per-tool list in `configs/global/labels.yaml`.

## Distribution targets (per 1000 samples)

| tool                  | share | notes |
|-----------------------|-------|-------|
| music.search_play     | 25%   | mix of mood / artist / genre / activity |
| message.compose_send  | 20%   | recipient + body explicit; send_now varies |
| route.plan_navigate   | 20%   | destination explicit; mode varies |
| search.web            | 25%   | factual + news_recency variants |
| answer.direct         | 10%   | small_talk + meta_app_question |

Language mix: zh-CN 50%, en-CA 50% (mark `language` field).

## Anti-patterns (reject if generated)

- Two tools could equally apply -> belongs in `dataset_synthetic_mixed.md`, not here.
- Required arg unresolvable -> belongs in `dataset_hard_cases.md`.
- Long freeform paragraphs -> only allowed under `answer.direct`.
- `needs_clarification: true` AND `clarification_question: null` -> contract violation.
- `reason_code` not in the closed vocabulary -> contract violation.

## Generation procedure (template-based smoke path)

Use `src/kair_models/datasets/build_synthetic.py --kind easy`.
The builder is deterministic given `--seed`. It renders templates from `tools.yaml` slot
definitions and rejects any generated sample that fails schema validation.

## LLM-based path (V1, optional)

If you regenerate via an external LLM, the prompt envelope to send to the LLM is below.
The LLM output is then routed through `validate_jsonl.py` and any rejected lines are dropped.

```
SYSTEM:
You produce one JSON object per line. Each object is a router training sample for the
kAir model subsystem. Conform exactly to RouterTrainingSample schema. No prose, no fences.

USER:
Generate {N} EASY samples (single-intent, all args resolvable, needs_clarification=false).
Tool: {tool_id}
Tool args spec: {args_yaml}
Allowed reason_codes: {reason_codes}
Language mix this batch: {lang}
```

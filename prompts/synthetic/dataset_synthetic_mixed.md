# prompt: dataset_synthetic_mixed

Generate utterances that exercise the router under realistic-but-not-pathological pressure:
multi-intent phrasing, code-switching (zh / en in one sentence), partial context dependency.

## Hard contract

Same RouterTrainingSample schema. `source: "synthetic"`, `provenance.generator: "dataset_synthetic_mixed"`.

## Mixed means

- Possibly two plausible tools, but one is clearly preferred when context is read.
- 0–1 args may be missing but recoverable from `context.recent_behavior` or `long_term_tags`.
- `needs_clarification: false` for ~80%, `true` for ~20% (clarify when context is silent on the missing slot).
- Code-switching: ~30% of samples should mix zh and en within the utterance.
- `confidence: 0.65 – 0.92` for routed; `0.40 – 0.70` for clarify.

## Distribution targets (per 1500 samples)

| tool                  | share |
|-----------------------|-------|
| music.search_play     | 22%   |
| message.compose_send  | 22%   |
| route.plan_navigate   | 22%   |
| search.web            | 22%   |
| answer.direct         | 12%   |

Language mix: zh-CN 40%, en-CA 30%, code-switched (zh+en) 30%.

## Required pattern coverage

Every batch must include at least:
- 5 utterances where `recent_behavior` flips the routing decision
- 5 utterances where `daypart` or `motion_context` resolves an ambiguous mode (e.g. transit at evening)
- 5 utterances where `long_term_tags` resolves artist/genre preference

## Anti-patterns

- Pure ambiguity with no context resolution -> goes to `dataset_hard_cases.md`.
- Two tools EXACTLY tied -> hard case, not mixed.
- Three+ intents in one utterance -> out of scope for Phase 1; drop.

## Generation procedure

`src/kair_models/datasets/build_synthetic.py --kind mixed --seed N`
Templates live in the same builder, marked `complexity=mixed`.

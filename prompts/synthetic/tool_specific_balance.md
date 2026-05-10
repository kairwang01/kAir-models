# prompt: tool_specific_balance

Force per-tool parity. Used in stage `tool_specific_balance` (rounds 10–12) to keep the model
from collapsing onto majority-class tools.

## Hard contract

Same schema. `source: "synthetic"`. `provenance.generator: "dataset_tool_specific_balance"`.
`provenance.shard` MUST encode the tool id, e.g. `tool_specific/music.search_play/shard_00`.

## Balance rule

For each tool in `configs/global/labels.yaml#tool_labels`, generate the SAME number of samples.
Default per-tool count: 200 (so 1000 total over 5 tools).

Within a tool's bucket, the reason_code distribution must touch every reason code listed for
that tool in `labels.yaml`. No reason code may exceed 40% of its tool's bucket.

## Realism vs. balance

This dataset is intentionally NOT representative of production distribution. It exists
to anchor recall on rare tools and rare reason codes. Combined-set training MUST mix it
with replay weights so per-tool macro F1 doesn't pay for it in tool accuracy.

## Generation procedure

`src/kair_models/datasets/build_synthetic.py --kind balance --seed N`
Builder iterates over (tool, reason_code) pairs and renders the matching template family.

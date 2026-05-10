"""MLX-LM LoRA trainer surface for Round 1.

Replaces the PyTorch + MPS trainer (`lora_round.py`) which was declared
unsupported on Apple Silicon for production seq_len after four blocked gate
runs. See `artifacts/reports/training/round_01_mps_blocker_decision.md`.

Surface preserved (interface boundary does NOT drift):
    - reads the same `round_01_mps_safe_recipe.yaml`
    - uses `kair_models.inference.router_prompt.build_messages` for prompts
    - reads the same packed shards via `pack_data` manifests
    - writes the LoRA adapter into the same `output.dir` as the PyTorch path

Surface forced to change (MLX-LM API + Apple Silicon constraints):
    - dtype is the model's native (bf16 in HF safetensors); MLX handles casting
      internally for Metal compute. The recipe's `dtype: float16` field is
      retained for interface stability but is informational only on this path.
    - per-row sample_weights are NOT applied in this dry-run shim (deferred —
      the MLX `default_loss` is unweighted). Real Round 1 training will need an
      MLX loss that respects `runtime_bridge` weighting; out of dry-run scope.
    - device is Metal via MLX, not torch.device("mps"). MLX bypasses PyTorch's
      MPS backend entirely.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Local imports kept lazy in functions to avoid pulling MLX/torch at module load
# time when the consumer only wants `_LoraSpec` or `read_recipe`.


@dataclass
class LoraSpec:
    rank: int
    alpha: int            # peft naming; MLX uses "scale". scale = alpha (we keep peft semantics)
    dropout: float
    target_modules: list[str]


@dataclass
class MlxRecipe:
    base_model_path: str
    output_dir: str
    lora: LoraSpec
    max_seq_len: int
    micro_batch: int
    grad_accum: int
    learning_rate: float
    seed: int


def read_recipe(recipe_path: Path) -> MlxRecipe:
    raw = yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8"))
    t = raw["training"]
    return MlxRecipe(
        base_model_path=raw["base_model"]["local_path"],
        output_dir=raw["output"]["dir"],
        lora=LoraSpec(
            rank=int(t["lora"]["rank"]),
            alpha=int(t["lora"]["alpha"]),
            dropout=float(t["lora"]["dropout"]),
            target_modules=list(t["lora"]["target_modules"]),
        ),
        max_seq_len=int(t["max_seq_len"]),
        micro_batch=int(t["micro_batch"]),
        grad_accum=int(t.get("grad_accum", 1)),
        learning_rate=float(t["learning_rate"]),
        seed=int(t["seed"]),
    )


def load_base_and_lora_mlx(recipe: MlxRecipe):
    """Load the BASE model + tokenizer via MLX-LM, attach LoRA in-place.

    Returns (model, tokenizer, n_trainable_params).
    """
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    print(f"[load] mlx_lm.load base_path={recipe.base_model_path}", flush=True)
    model, tok = load(recipe.base_model_path)
    n_layers = len(model.layers)
    print(f"[load] model_loaded num_blocks={n_layers}", flush=True)

    # MLX-LM's `linear_to_lora_layers` matches `keys` against the FULL
    # per-layer relative path (e.g. `self_attn.q_proj`, `mlp.gate_proj`),
    # NOT against the leaf module name. peft / our recipe specifies leaf
    # names (`q_proj`, `gate_proj`). Translate by scanning the actual
    # module tree of one decoder layer and finding paths whose leaf segment
    # matches a recipe-listed leaf name. Qwen3.5-0.8B uses Qwen3Next, a
    # hybrid stack: 18 layers expose `linear_attn` (GatedDeltaNet — keys
    # `out_proj`, `in_proj_a`, `in_proj_b`, `in_proj_z`, `in_proj_qkv`)
    # and 6 layers expose `self_attn` (keys `q_proj`, `k_proj`, `v_proj`,
    # `o_proj`); ALL 24 expose `mlp.{gate,up,down}_proj`. We collect every
    # full path across the whole stack so both layer kinds are covered.
    leaf_targets = set(recipe.lora.target_modules)
    full_keys: set[str] = set()
    for _layer_idx, layer in enumerate(model.layers):
        for path, _mod in layer.named_modules():
            if not path:
                continue
            if path.rsplit(".", 1)[-1] in leaf_targets:
                full_keys.add(path)
    full_keys_list = sorted(full_keys)

    # MLX-LM official LoRA path freezes the base model BEFORE inserting LoRA
    # layers; the LoRA factories (LoRALinear.from_base) create their adapter
    # weights as trainable, so only LoRA params remain trainable after.
    # Without this freeze, model.trainable_parameters() returns ALL params.
    model.freeze()

    # MLX-LM uses `scale` where peft uses `alpha`. Convention in MLX defaults
    # is `scale = alpha`; we preserve peft naming end-to-end.
    lora_cfg = {
        "rank":    recipe.lora.rank,
        "scale":   float(recipe.lora.alpha),
        "dropout": recipe.lora.dropout,
        "keys":    full_keys_list,
    }
    print(f"[load] lora_cfg.recipe_leaf_targets={sorted(leaf_targets)}",
          flush=True)
    print(f"[load] lora_cfg.resolved_full_keys (n={len(full_keys_list)}): "
          f"{full_keys_list}", flush=True)
    linear_to_lora_layers(model, num_layers=n_layers, config=lora_cfg)
    model.train()
    n_trainable = sum(
        v.size for _, v in tree_flatten_trainable(model)
    )
    print(f"[load] lora_attached trainable_params={n_trainable}", flush=True)
    return model, tok, n_trainable


def tree_flatten_trainable(model):
    from mlx.utils import tree_flatten
    return tree_flatten(model.trainable_parameters())


def row_to_chat_tokens(row: dict[str, Any], tokenizer, max_seq_len: int):
    """Convert one packed row -> (token_ids, prompt_offset).

    Mirrors `lora_round._row_to_inputs` but emits MLX-trainer-compatible tuple:
        - tokens: full SYSTEM + USER + ASSISTANT chat-templated ids
        - prompt_offset: len of prompt-only tokens (everything before assistant
          completion is masked from loss)
    """
    from kair_models.inference import router_prompt

    utterance = row.get("utterance") or row.get("input")
    label = row.get("label") or row.get("target")
    if not utterance or label is None:
        return None

    prompt_msgs = router_prompt.build_messages(utterance, with_examples=False)
    full_msgs = list(prompt_msgs) + [
        {"role": "assistant",
         "content": json.dumps(label, ensure_ascii=False)}
    ]
    full_tokens = tokenizer.apply_chat_template(full_msgs, return_dict=False)
    prompt_only = tokenizer.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, return_dict=False,
    )
    if not full_tokens or not prompt_only:
        return None
    if len(prompt_only) >= max_seq_len:
        return None
    if len(full_tokens) > max_seq_len:
        full_tokens = full_tokens[:max_seq_len]
    return full_tokens, len(prompt_only)


def compute_row_weight(row: dict[str, Any], apply_runtime_weights: bool) -> float:
    """Return the per-row sample weight used by the weighted loss.

    - If the source disables runtime weights (`apply_runtime_sample_weights:
      false` in the recipe, passed here as `apply_runtime_weights=False`),
      weight is 1.0 unconditionally.
    - Otherwise, if the row has a `runtime_bridge` payload, compute via the
      frozen Round-1 map (terminal outcome * feedback multiplier * execution
      return multiplier, capped at CAP) from
      `kair_models.training.runtime_weights.compute_runtime_row_weight`.
    - Otherwise (weights enabled but row has no bridge), 1.0 as documented.
    """
    if not apply_runtime_weights:
        return 1.0
    if "runtime_bridge" not in row or not row.get("runtime_bridge"):
        return 1.0
    from kair_models.training.runtime_weights import compute_runtime_row_weight
    return compute_runtime_row_weight(row).final


def row_to_weighted_sample(
    row: dict[str, Any],
    tokenizer,
    max_seq_len: int,
    apply_runtime_weights: bool,
) -> tuple[list[int], int, float] | None:
    """(tokens, prompt_offset, sample_weight) — None on any skip condition."""
    t = row_to_chat_tokens(row, tokenizer, max_seq_len)
    if t is None:
        return None
    tokens, prompt_offset = t
    w = compute_row_weight(row, apply_runtime_weights)
    return tokens, prompt_offset, float(w)


class SingleSampleDataset:
    """Minimal dataset returning one (tokens, prompt_offset) tuple.

    `mlx_lm.tuner.trainer.iterate_batches` requires `len(dataset) >= batch_size`
    and `len(dataset[i][0])` to work. This class satisfies both.
    """

    def __init__(self, samples: list[tuple[list[int], int]]):
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int):
        return self._samples[idx]

    def process(self, d):
        return d


class WeightedSampleDataset:
    """Dataset of (tokens, prompt_offset, sample_weight) triples.

    Consumed by `iterate_weighted_batches` which yields (batch, lengths,
    weights) to the weighted loss.
    """

    def __init__(self, samples: list[tuple[list[int], int, float]]):
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int):
        return self._samples[idx]

    def process(self, d):
        return d


def iterate_weighted_batches(
    dataset,
    batch_size: int,
    max_seq_length: int,
    loop: bool = False,
    seed: int | None = None,
    comm_group=None,
):
    """Yield (batch_arr[B,T], lengths_arr[B,2], weights_arr[B]) for weighted loss.

    Adapted from `mlx_lm.tuner.trainer.iterate_batches` but reads a 3-tuple
    per sample and emits a 3-element batch tuple so the trainer invokes
    `loss(model, batch, lengths, weights)`.
    """
    import mlx.core as mx
    import numpy as np

    len_fn = lambda idx: len(dataset[idx][0])
    idx = sorted(range(len(dataset)), key=len_fn)
    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset must have at least batch_size={batch_size}"
            f" examples but only has {len(dataset)}."
        )

    if comm_group is not None:
        offset = comm_group.rank()
        step = comm_group.size()
    else:
        offset = 0
        step = 1
    if batch_size % step != 0:
        raise ValueError("The batch size must be divisible by the number of workers")

    batch_idx = [
        idx[i + offset : i + offset + batch_size : step]
        for i in range(0, len(idx) - batch_size + 1, batch_size)
    ]
    if seed:
        np.random.seed(seed)
    first_pass = True
    while True:
        indices = np.random.permutation(len(batch_idx))
        for i in indices:
            batch = [dataset[j] for j in batch_idx[i]]
            toks_list   = [b[0] for b in batch]
            offsets     = [b[1] for b in batch]
            weights_raw = [float(b[2]) for b in batch]
            lengths     = [len(x) for x in toks_list]
            if max(lengths) > max_seq_length:
                print(
                    f"[WARNING] Some sequences ({max(lengths)} tokens) exceed "
                    f"max_seq_length={max_seq_length}; will be truncated.",
                    flush=True,
                )

            pad_to = 32
            max_length_in_batch = 1 + pad_to * ((max(lengths) + pad_to - 1) // pad_to)
            max_length_in_batch = min(max_length_in_batch, max_seq_length)

            batch_arr = np.zeros((batch_size // step, max_length_in_batch), np.int32)
            for j in range(batch_size // step):
                truncated = min(lengths[j], max_seq_length)
                batch_arr[j, :truncated] = toks_list[j][:truncated]
                lengths[j] = truncated
            yield (
                mx.array(batch_arr),
                mx.array(list(zip(offsets, lengths))),
                mx.array(weights_raw, dtype=mx.float32),
            )
        first_pass = False
        if not loop:
            break


def make_weighted_loss(stash: dict):
    """Build a weighted loss fn that mirrors MLX-LM's `default_loss` but
    multiplies per-sample weight across each row's masked completion tokens,
    AND stashes raw + weighted values + per-batch weight stats into `stash`
    so the caller can log them.

    Returned signature: `(model, batch, lengths, weights) -> (wloss, ntoks)`.
    """
    import mlx.core as mx
    import mlx.nn as nn

    def weighted_loss(model, batch, lengths, weights):
        inputs  = batch[:, :-1]
        targets = batch[:, 1:]
        logits  = model(inputs)

        steps = mx.arange(1, targets.shape[1] + 1)
        mask  = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])

        ce    = nn.losses.cross_entropy(logits, targets) * mask
        ce32  = ce.astype(mx.float32)
        ntoks = mask.sum()

        # Raw unweighted loss — for diagnostic / report parity with default_loss.
        raw_loss = ce32.sum() / ntoks

        # Weighted: each sample's token CE scaled by that sample's weight.
        # Normalize by sum of (weight * mask) so losses remain on a comparable
        # scale — i.e. weighted token mean. This preserves gradient-scale
        # similarity to the raw loss when weights ≈ 1, but gives high-weight
        # samples correspondingly more pull on the gradient.
        w2d             = mx.broadcast_to(weights[:, None], ce32.shape)
        weighted_num    = (ce32 * w2d * mask).sum()
        weighted_denom  = (w2d * mask).sum()
        weighted_loss_v = weighted_num / weighted_denom

        stash["raw_loss"]       = raw_loss
        stash["weighted_loss"]  = weighted_loss_v
        stash["ntoks"]          = ntoks
        stash["weights_mean"]   = mx.mean(weights)
        stash["weights_min"]    = mx.min(weights)
        stash["weights_max"]    = mx.max(weights)
        return weighted_loss_v, ntoks

    return weighted_loss

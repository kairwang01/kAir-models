"""Minimum real training surface for Round 1.

Scope: transformers + peft, LoRA single-round only. Not a general framework.
Public surface (all lazy-imported — the MLX path does NOT want torch pulled in
via the old `lora_round` module):
    - pack_data:        raw -> processed shards + manifests
    - runtime_weights:  per-row weight for runtime_enriched_v1
    - lora_round:       PyTorch+peft single-round LoRA trainer (deprecated path)
    - lora_round_mlx:   MLX-LM single-round LoRA trainer (current path)

Explicit submodule imports still work — Python's import system resolves
`from kair_models.training.pack_data import X` without this file needing to
pre-import anything. The prior eager import of `lora_round` triggered a
torch import chain that breaks MLX-only environments (where torch is
intentionally absent).
"""
__all__ = ["lora_round", "lora_round_mlx", "pack_data", "runtime_weights"]

"""Inference-side scaffolding: canonical output adapter, base smoke runner, baseline predictor.

The adapter is the single chokepoint between any decoder (HF / MLX / llama.cpp)
and the rest of the system. It:
  - normalizes well-known field-name drift (arguments -> args, message -> message_body)
  - strictly validates against frozen contracts (tools.yaml + labels.yaml + router_sample.schema.json)
  - records every violation by typed code so analysis is not freeform string-clustering
"""

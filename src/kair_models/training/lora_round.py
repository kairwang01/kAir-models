"""Minimum LoRA trainer for one Round.

Strict scope:
    - transformers + peft + torch (MPS or CPU). No mlx_lm. No 8-bit. No frameworks.
    - One round = (load base) -> (apply LoRA) -> (train N steps on a 3-source
      mixture with per-row weights) -> (save adapter.safetensors + log).
    - DOES NOT compute eval_metrics or gate_report — those are produced by the
      evaluation pipeline AFTER training.

Output layout (under --output-dir):
    adapter.safetensors             # peft LoRA adapter weights
    adapter_config.json             # peft LoRA config (auto)
    round_config_snapshot.yaml      # the recipe + runtime-weights yaml resolved at run-time
    train_log.jsonl                 # one JSON line per step
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from kair_models.inference import router_prompt
from kair_models.training.pack_data import iter_rows_from_manifest, load_manifest
from kair_models.training.runtime_weights import (
    WeightBreakdown,
    compute_runtime_row_weight,
)


# ----- recipe loading -----

@dataclass
class MixtureSource:
    source_id: str
    weight: float                # fraction of each batch sampled from this source
    manifest_path: str
    is_runtime: bool             # apply per-row runtime weights iff True


@dataclass
class TrainerCfg:
    base_model_path: str
    output_dir: str
    steps: int
    micro_batch: int
    grad_accum: int
    max_seq_len: int
    learning_rate: float
    warmup_steps: int
    seed: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    device: str
    dtype: str
    sources: list[MixtureSource]


def load_recipe(recipe_path: Path) -> TrainerCfg:
    r = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    t = r["training"]
    sources = []
    for s in r["data_mixture"]:
        sources.append(MixtureSource(
            source_id=s["source_id"],
            weight=float(s["weight"]),
            manifest_path=s["manifest"],
            is_runtime=bool(s.get("apply_runtime_sample_weights", False)),
        ))
    if abs(sum(s.weight for s in sources) - 1.0) > 1e-6:
        raise ValueError(f"data_mixture weights must sum to 1.0; got {sum(s.weight for s in sources)}")
    return TrainerCfg(
        base_model_path=r["base_model"]["local_path"],
        output_dir=r["output"]["dir"],
        steps=int(t["steps"]),
        micro_batch=int(t["micro_batch"]),
        grad_accum=int(t["grad_accum"]),
        max_seq_len=int(t["max_seq_len"]),
        learning_rate=float(t["learning_rate"]),
        warmup_steps=int(t["warmup_steps"]),
        seed=int(t["seed"]),
        lora_rank=int(t["lora"]["rank"]),
        lora_alpha=int(t["lora"]["alpha"]),
        lora_dropout=float(t["lora"]["dropout"]),
        target_modules=list(t["lora"]["target_modules"]),
        device=str(t.get("device", "auto")),
        dtype=str(t.get("dtype", "bfloat16")),
        sources=sources,
    )


# ----- dataset -----

def _row_to_inputs(row: dict[str, Any], tokenizer, max_seq_len: int) -> dict[str, torch.Tensor] | None:
    """Render one row to (input_ids, labels) with prompt tokens masked.

    Training prompt is the lean post-fine-tune form: SYSTEM + user, no few-shots.
    """
    label = row.get("label")
    utterance = row.get("utterance")
    if not label or not utterance:
        return None

    prompt_msgs = router_prompt.build_messages(utterance, with_examples=False)
    prompt_str: str = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    target_str = json.dumps(label, ensure_ascii=False) + tokenizer.eos_token

    prompt_ids = tokenizer(prompt_str, add_special_tokens=False, return_tensors=None)["input_ids"]
    target_ids = tokenizer(target_str, add_special_tokens=False, return_tensors=None)["input_ids"]
    if not prompt_ids or not target_ids:
        return None

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + list(target_ids)
    if len(input_ids) > max_seq_len:
        # right-truncate; if it eats into the target we drop the row
        if len(prompt_ids) >= max_seq_len:
            return None
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels":    torch.tensor(labels, dtype=torch.long),
    }


class _MixtureStream(IterableDataset):
    """Stream rows from N sources with target sampling probabilities.

    Per-batch composition is enforced over a long horizon by independent
    Bernoulli draws per row; for the small batch sizes used here we tolerate
    the natural variance.
    """

    def __init__(self, sources: list[MixtureSource], tokenizer, max_seq_len: int, seed: int):
        super().__init__()
        self.sources = sources
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)
        self._shuffled: list[list[dict[str, Any]]] = []
        for s in sources:
            rows = list(iter_rows_from_manifest(load_manifest(Path(s.manifest_path).parent)))
            r = random.Random(seed + hash(s.source_id) % (2**31))
            r.shuffle(rows)
            self._shuffled.append(rows)
        self._cursors = [0 for _ in sources]

    def _next_from(self, i: int) -> dict[str, Any]:
        rows = self._shuffled[i]
        c = self._cursors[i]
        if c >= len(rows):
            self._cursors[i] = 0
            self.rng.shuffle(rows)
            c = 0
        row = rows[c]
        self._cursors[i] = c + 1
        return row

    def __iter__(self) -> Iterator[dict[str, Any]]:
        weights = [s.weight for s in self.sources]
        while True:
            i = self.rng.choices(range(len(self.sources)), weights=weights, k=1)[0]
            row = self._next_from(i)
            inp = _row_to_inputs(row, self.tokenizer, self.max_seq_len)
            if inp is None:
                continue
            if self.sources[i].is_runtime:
                wb = compute_runtime_row_weight(row)
                inp["sample_weight"] = torch.tensor(wb.final, dtype=torch.float32)
                inp["_weight_breakdown"] = asdict(wb)
            else:
                inp["sample_weight"] = torch.tensor(1.0, dtype=torch.float32)
                inp["_weight_breakdown"] = None
            inp["_source_id"] = self.sources[i].source_id
            yield inp


def _collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor | list]:
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels    = torch.full((len(batch), max_len), -100,    dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        labels[i,    :L] = b["labels"]
        attention[i, :L] = 1
    sample_w = torch.stack([b["sample_weight"] for b in batch])
    return {
        "input_ids":      input_ids,
        "labels":         labels,
        "attention_mask": attention,
        "sample_weights": sample_w,
        "_source_ids":    [b["_source_id"] for b in batch],
        "_weight_breakdowns": [b["_weight_breakdown"] for b in batch],
    }


# ----- model loading + LoRA -----

def _resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def load_base_and_lora(cfg: TrainerCfg):
    """Load BASE model + tokenizer, attach LoRA adapter.

    The recipe's requested dtype is treated as a HARD constraint. The chain is:

      1. Read model config.json `torch_dtype` (evidence #2 in the dtype chain).
      2. Call `from_pretrained(dtype=requested)` (transformers may silently
         override this with config.torch_dtype on some model + version combos —
         Qwen3.5-0.8B is one such case).
      3. Inspect post-load `next(model.parameters()).dtype` (evidence #3).
      4. If it does not match the recipe, force `model.to(dtype=requested)` on
         CPU and re-inspect.
      5. If it STILL does not match, raise RuntimeError — silent dtype downgrade
         is forbidden because it has hidden the bf16+MPS+long-seq pathology
         twice already (gate v2 + safe-recipe gate).
    """
    from transformers import AutoConfig

    device = _resolve_device(cfg.device)
    requested_dtype = _resolve_dtype(cfg.dtype)

    # ---- evidence #1: recipe requested dtype ----
    print(f"[load] recipe_requested_dtype={cfg.dtype} ({requested_dtype})", flush=True)

    # ---- evidence #2: model config torch_dtype (BEFORE weight load) ----
    _cfg_obj = AutoConfig.from_pretrained(cfg.base_model_path, trust_remote_code=True)
    cfg_torch_dtype = getattr(_cfg_obj, "torch_dtype", None)
    print(f"[load] model_config_torch_dtype={cfg_torch_dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg.base_model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_path,
        dtype=requested_dtype,
        trust_remote_code=True,
    )

    # ---- evidence #3: actual first-param dtype after from_pretrained ----
    post_load_dtype = next(model.parameters()).dtype
    print(f"[load] post_from_pretrained_first_param_dtype={post_load_dtype}", flush=True)

    # ---- enforce: cast on CPU if needed, then re-check ----
    if post_load_dtype != requested_dtype:
        print(f"[load] from_pretrained did NOT honor dtype; "
              f"forcing model.to(dtype={requested_dtype}) on CPU", flush=True)
        model = model.to(dtype=requested_dtype)
        post_cast_dtype = next(model.parameters()).dtype
        print(f"[load] post_to_dtype_first_param_dtype={post_cast_dtype}", flush=True)
        if post_cast_dtype != requested_dtype:
            raise RuntimeError(
                f"requested dtype {requested_dtype} not honored after "
                f"from_pretrained(dtype=...) AND model.to(dtype=...); "
                f"first_param_dtype={post_cast_dtype}, "
                f"config.torch_dtype={cfg_torch_dtype}"
            )

    # Move to device AFTER dtype is locked in.
    model.to(device)
    final_dtype = next(model.parameters()).dtype
    print(f"[load] final_first_param dtype={final_dtype} device={next(model.parameters()).device}",
          flush=True)
    if final_dtype != requested_dtype:
        raise RuntimeError(
            f"requested dtype {requested_dtype} not honored after .to(device); "
            f"first_param_dtype={final_dtype}"
        )

    lora = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    return model, tok, device


# ----- training loop -----

def _lr_at(step: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    return base_lr


def _weighted_lm_loss(logits: torch.Tensor, labels: torch.Tensor,
                      sample_weights: torch.Tensor) -> torch.Tensor:
    """Causal LM loss with per-row weighting.

    Standard shift: predict token t from position t-1.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    B, T, V = shift_logits.shape
    flat_logits = shift_logits.view(B * T, V)
    flat_labels = shift_labels.view(B * T)
    per_token = torch.nn.functional.cross_entropy(flat_logits, flat_labels,
                                                  ignore_index=-100, reduction="none")
    per_token = per_token.view(B, T)
    mask = (shift_labels != -100).float()
    per_row = (per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    w = sample_weights.to(per_row.device, dtype=per_row.dtype)
    return (per_row * w).sum() / w.sum().clamp_min(1.0)


def train(cfg: TrainerCfg, *, max_steps_override: int | None = None,
          log_every: int = 1) -> dict[str, Any]:
    """Run the training loop. Returns a summary dict written to disk by the caller.

    `max_steps_override` lets callers (dry-run gate) cut the run to N>0 steps.
    """
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = out_dir / "train_log.jsonl"
    train_log_path.write_text("", encoding="utf-8")  # truncate

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    print(f"[train] loading base from {cfg.base_model_path} ...", file=sys.stderr)
    model, tok, device = load_base_and_lora(cfg)
    model.train()

    print(f"[train] building mixture stream ({len(cfg.sources)} sources) ...", file=sys.stderr)
    stream = _MixtureStream(cfg.sources, tok, cfg.max_seq_len, seed=cfg.seed)
    it = iter(stream)
    pad_id = tok.pad_token_id

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
    )

    total_steps = max_steps_override if max_steps_override is not None else cfg.steps
    print(f"[train] starting {total_steps} steps "
          f"(micro_batch={cfg.micro_batch}, grad_accum={cfg.grad_accum}) on {device}",
          file=sys.stderr)

    summary: dict[str, Any] = {
        "steps_run": 0,
        "examples_seen": 0,
        "wallclock_seconds": 0.0,
    }
    t_start = time.perf_counter()

    with train_log_path.open("a", encoding="utf-8") as logf:
        for step in range(total_steps):
            optim.zero_grad(set_to_none=True)
            step_loss = 0.0
            source_counts: dict[str, int] = {}
            runtime_w_sum = 0.0
            runtime_w_n = 0
            for accum_i in range(cfg.grad_accum):
                batch = [next(it) for _ in range(cfg.micro_batch)]
                col = _collate(batch, pad_id=pad_id)
                input_ids = col["input_ids"].to(device)
                labels    = col["labels"].to(device)
                attn      = col["attention_mask"].to(device)
                sw        = col["sample_weights"].to(device)

                out = model(input_ids=input_ids, attention_mask=attn)
                loss = _weighted_lm_loss(out.logits, labels, sw) / cfg.grad_accum
                loss.backward()
                step_loss += float(loss.detach().item()) * cfg.grad_accum / cfg.grad_accum

                for sid in col["_source_ids"]:
                    source_counts[sid] = source_counts.get(sid, 0) + 1
                for wb, sid in zip(col["_weight_breakdowns"], col["_source_ids"]):
                    if wb is not None:
                        runtime_w_sum += float(wb["final"])
                        runtime_w_n += 1
                summary["examples_seen"] += len(batch)

            lr = _lr_at(step, cfg.learning_rate, cfg.warmup_steps)
            for g in optim.param_groups:
                g["lr"] = lr
            optim.step()

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            line = {
                "step": step,
                "loss": step_loss / cfg.grad_accum,
                "lr": lr,
                "source_counts_in_step": source_counts,
                "runtime_weight_mean_in_step": (runtime_w_sum / runtime_w_n) if runtime_w_n else None,
                "elapsed_ms_total": int(elapsed_ms),
            }
            if step % log_every == 0 or step == total_steps - 1:
                logf.write(json.dumps(line, ensure_ascii=False) + "\n")
                logf.flush()
                print(f"[step {step:>4}/{total_steps}] loss={line['loss']:.4f} lr={lr:.2e} "
                      f"src={source_counts} rt_w_mean={line['runtime_weight_mean_in_step']}",
                      file=sys.stderr)
            summary["steps_run"] = step + 1

    summary["wallclock_seconds"] = time.perf_counter() - t_start

    print(f"[train] saving LoRA adapter -> {out_dir}", file=sys.stderr)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    # Normalize filename to round-spec: adapter.safetensors
    src = out_dir / "adapter_model.safetensors"
    dst = out_dir / "adapter.safetensors"
    if src.exists():
        if dst.exists():
            dst.unlink()
        src.rename(dst)
    summary["adapter_path"] = str(dst)
    summary["adapter_bytes"] = dst.stat().st_size if dst.exists() else 0
    summary["adapter_sha256"] = _sha256_file(dst) if dst.exists() else None
    return summary


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----- CLI -----

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True, help="path to round_NN_release_recipe.yaml")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="if set, override recipe.training.steps (used for dry-run)")
    ap.add_argument("--output-dir", default=None,
                    help="if set, override recipe.output.dir")
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args(argv)

    cfg = load_recipe(Path(args.recipe))
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.steps = args.max_steps

    summary = train(cfg, max_steps_override=args.max_steps, log_every=args.log_every)

    # Snapshot the resolved recipe + the runtime-weights file alongside the adapter.
    snap = {
        "recipe_path": str(Path(args.recipe).resolve()),
        "output_dir": cfg.output_dir,
        "training_summary": summary,
        "resolved_cfg": {
            "base_model_path": cfg.base_model_path,
            "steps": cfg.steps,
            "micro_batch": cfg.micro_batch,
            "grad_accum": cfg.grad_accum,
            "max_seq_len": cfg.max_seq_len,
            "learning_rate": cfg.learning_rate,
            "warmup_steps": cfg.warmup_steps,
            "seed": cfg.seed,
            "lora_rank": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "target_modules": cfg.target_modules,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "sources": [{"source_id": s.source_id, "weight": s.weight,
                         "manifest_path": s.manifest_path,
                         "apply_runtime_sample_weights": s.is_runtime}
                        for s in cfg.sources],
        },
    }
    snap_path = Path(cfg.output_dir) / "round_config_snapshot.yaml"
    snap_path.write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True),
                         encoding="utf-8")
    print(f"[train] snapshot -> {snap_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Round-1 MPS isolation probes — 4 minimum-trainable-path checks, fail-fast.

Goal: locate the smallest MPS path that survives, after the bf16 gate hung in
forward. Probes are intentionally TINY (batch=1, seq_len=64) and DO NOT use the
trainer / mixture stream / data manifests. They touch only:

    - transformers.AutoModelForCausalLM (base)
    - peft.LoraConfig + get_peft_model
    - torch.optim.AdamW
    - torch.mps.synchronize()

Order is fixed:
    1. base_forward       — pure forward, no LoRA
    2. base_backward      — same + loss.backward (no optimizer)
    3. lora_forward       — attach LoRA, pure forward
    4. lora_one_step      — LoRA + forward + backward + optimizer.step

A pass requires an actual MPS-resident forward/backward to complete and print
timing diagnostics. Hard outer timeout = 1500 s. The first failing probe stops
the chain. Output: artifacts/reports/training/round_01_mps_isolation_probe_report.json
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("PYTHONUNBUFFERED",            "1")

import argparse
import json
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPORT_PATH = Path("artifacts/reports/training/round_01_mps_isolation_probe_report.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def diag(msg: str) -> None:
    print(f"[diag] {msg}", flush=True)


def probe_line(probe_id: str, status: str, **kw) -> None:
    extras = " ".join(f"{k}={v}" for k, v in kw.items())
    print(f"[probe:{probe_id}] {status} {extras}".rstrip(), flush=True)


class HardTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise HardTimeout("hard outer timeout exceeded")


def _build_tiny_batch(tokenizer, device, seq_len: int):
    """Build a (1 x seq_len) synthetic batch with prompt half masked.

    No data files, no chat template — just a deterministic token sequence so
    the probe touches nothing but the model + loss.
    """
    import torch
    vocab = tokenizer.vocab_size
    g = torch.Generator().manual_seed(20260420)
    ids = torch.randint(low=10, high=min(vocab, 30000), size=(1, seq_len),
                        generator=g, dtype=torch.long).to(device)
    labels = ids.clone()
    labels[:, : seq_len // 2] = -100        # mask prompt half
    attn = torch.ones_like(ids).to(device)
    return ids, labels, attn


def _weighted_lm_loss(logits, labels):
    import torch
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    B, T, V = shift_logits.shape
    return torch.nn.functional.cross_entropy(
        shift_logits.view(B * T, V), shift_labels.view(B * T),
        ignore_index=-100, reduction="mean",
    )


def _mps_sync():
    import torch
    if hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _load_base(base_path: str, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True,
                                         local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_path, dtype=dtype, trust_remote_code=True, local_files_only=True,
    )
    model.config.use_cache = False
    model.to(device)
    return model, tok


def _attach_lora(model, target_modules: list[str], rank: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def _read_recipe(recipe_path: Path) -> dict[str, Any]:
    return yaml.safe_load(recipe_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dtype", choices=["float16"], default="float16")
    ap.add_argument("--hard-timeout-sec", type=int, default=1500)
    args = ap.parse_args(argv)

    started_at = _now_iso()
    diag(f"started_at_utc={started_at}")
    diag(f"PYTORCH_ENABLE_MPS_FALLBACK={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}")
    diag(f"hard_timeout_sec={args.hard_timeout_sec}")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(args.hard_timeout_sec)

    probes_run: list[dict[str, Any]] = []
    in_progress: str | None = None

    def finalize(*, all_passed: bool, last_failure_category: str | None) -> int:
        report = {
            "schema":             "kAir_models.training.mps_isolation_probe_report/v1",
            "started_at_utc":     started_at,
            "finished_at_utc":    _now_iso(),
            "verdict":            "PASS" if all_passed else "FAIL",
            "round_1_ready":      "yes" if all_passed else "no",
            "failure_category":   last_failure_category,
            "in_progress_at_end": in_progress,
            "common_params": {
                "device":     "mps",
                "dtype":      args.dtype,
                "seq_len":    args.seq_len,
                "batch_size": args.batch_size,
            },
            "probes_total":  4,
            "probes_passed": sum(1 for p in probes_run if p["passed"]),
            "probes":        probes_run,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        probe_line("summary", report["verdict"],
                   probes_passed=report["probes_passed"],
                   failure_category=last_failure_category,
                   round_1_ready=report["round_1_ready"])
        return 0 if all_passed else 1

    # ---- import torch + peft ----
    try:
        import torch
        from peft import LoraConfig  # noqa: F401
    except Exception as e:
        probes_run.append({"id": "imports", "passed": False, "error": repr(e)})
        return finalize(all_passed=False,
                        last_failure_category="import_dependency_failure")

    if not torch.backends.mps.is_available():
        probes_run.append({"id": "mps_available", "passed": False,
                           "error": "torch.backends.mps.is_available()=False"})
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")

    recipe = _read_recipe(Path(args.recipe))
    base_path = recipe["base_model"]["local_path"]
    target_modules = recipe["training"]["lora"]["target_modules"]
    rank   = int(recipe["training"]["lora"]["rank"])
    alpha  = int(recipe["training"]["lora"]["alpha"])
    drop   = float(recipe["training"]["lora"]["dropout"])
    diag(f"base_path={base_path}")
    diag(f"target_modules={target_modules} rank={rank} alpha={alpha} dropout={drop}")

    device = torch.device("mps")
    dtype  = {"float16": torch.float16}[args.dtype]
    diag(f"selected_device={device} dtype={dtype} seq_len={args.seq_len} "
         f"batch_size={args.batch_size}")

    # ===== Probe 1: base_forward (no LoRA) =====
    in_progress = "base_forward"
    probe_line("base_forward", "START")
    try:
        t0 = time.perf_counter()
        base_model, tok = _load_base(base_path, device, dtype)
        load_sec = round(time.perf_counter() - t0, 2)
        diag(f"base_loaded load_sec={load_sec} "
             f"first_param={next(base_model.parameters()).device}/"
             f"{next(base_model.parameters()).dtype}")
        ids, labels, attn = _build_tiny_batch(tok, device, args.seq_len)
        base_model.eval()
        _mps_sync()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = base_model(input_ids=ids, attention_mask=attn)
        _mps_sync()
        forward_sec = round(time.perf_counter() - t1, 2)
        loss = float(_weighted_lm_loss(out.logits, labels).item())
        probes_run.append({"id": "base_forward", "passed": True,
                           "load_sec": load_sec, "forward_sec": forward_sec,
                           "loss": round(loss, 4),
                           "device": str(device), "dtype": str(dtype),
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_forward", "PASS",
                   load_sec=load_sec, forward_sec=forward_sec, loss=round(loss, 4))
    except HardTimeout as e:
        probes_run.append({"id": "base_forward", "passed": False, "error": str(e),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_forward", "FAIL", error="hard_timeout")
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")
    except Exception as e:
        probes_run.append({"id": "base_forward", "passed": False,
                           "error": repr(e), "trace": traceback.format_exc(),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_forward", "FAIL", error=type(e).__name__)
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")

    # ===== Probe 2: base_backward (no LoRA, requires_grad on base) =====
    in_progress = "base_backward"
    probe_line("base_backward", "START")
    try:
        # Re-enable grads on a SMALL subset only — making the whole 0.8B base
        # require_grad would explode memory. Just unfreeze the embedding to get
        # a real backward signal through the network.
        for p in base_model.parameters():
            p.requires_grad = False
        # Pick one trainable target — last layer norm or output embeddings
        trained_param = None
        for name, p in base_model.named_parameters():
            if "embed_tokens" in name or "lm_head" in name:
                p.requires_grad = True
                trained_param = name
                break
        if trained_param is None:
            raise RuntimeError("no candidate parameter found to enable grad on for base_backward")
        diag(f"base_backward: enabled grad on {trained_param}")
        base_model.train()
        ids, labels, attn = _build_tiny_batch(tok, device, args.seq_len)
        _mps_sync()
        t0 = time.perf_counter()
        out = base_model(input_ids=ids, attention_mask=attn)
        loss = _weighted_lm_loss(out.logits, labels)
        _mps_sync()
        forward_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        loss.backward()
        _mps_sync()
        backward_sec = round(time.perf_counter() - t1, 2)
        probes_run.append({"id": "base_backward", "passed": True,
                           "trained_param": trained_param,
                           "forward_sec": forward_sec,
                           "backward_sec": backward_sec,
                           "loss": round(float(loss.item()), 4),
                           "device": str(device), "dtype": str(dtype),
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_backward", "PASS",
                   forward_sec=forward_sec, backward_sec=backward_sec)
        # release base — probes 3+4 will reload with LoRA from a fresh base
        del base_model
        import gc; gc.collect()
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except HardTimeout as e:
        probes_run.append({"id": "base_backward", "passed": False, "error": str(e),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_backward", "FAIL", error="hard_timeout")
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")
    except Exception as e:
        probes_run.append({"id": "base_backward", "passed": False,
                           "error": repr(e), "trace": traceback.format_exc(),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("base_backward", "FAIL", error=type(e).__name__)
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")

    # ===== Probe 3: lora_forward =====
    in_progress = "lora_forward"
    probe_line("lora_forward", "START")
    try:
        t0 = time.perf_counter()
        base_model, tok = _load_base(base_path, device, dtype)
        load_sec = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        lora_model = _attach_lora(base_model, target_modules, rank, alpha, drop)
        attach_sec = round(time.perf_counter() - t1, 2)
        n_train = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
        diag(f"lora_attached load_sec={load_sec} attach_sec={attach_sec} "
             f"trainable_params={n_train}")
        lora_model.eval()
        ids, labels, attn = _build_tiny_batch(tok, device, args.seq_len)
        _mps_sync()
        t2 = time.perf_counter()
        with torch.no_grad():
            out = lora_model(input_ids=ids, attention_mask=attn)
        _mps_sync()
        forward_sec = round(time.perf_counter() - t2, 2)
        loss = float(_weighted_lm_loss(out.logits, labels).item())
        probes_run.append({"id": "lora_forward", "passed": True,
                           "load_sec": load_sec, "attach_sec": attach_sec,
                           "forward_sec": forward_sec,
                           "trainable_params": int(n_train),
                           "loss": round(loss, 4),
                           "device": str(device), "dtype": str(dtype),
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_forward", "PASS",
                   forward_sec=forward_sec, trainable_params=n_train)
    except HardTimeout as e:
        probes_run.append({"id": "lora_forward", "passed": False, "error": str(e),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_forward", "FAIL", error="hard_timeout")
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")
    except Exception as e:
        probes_run.append({"id": "lora_forward", "passed": False,
                           "error": repr(e), "trace": traceback.format_exc(),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_forward", "FAIL", error=type(e).__name__)
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")

    # ===== Probe 4: lora_one_step =====
    in_progress = "lora_one_step"
    probe_line("lora_one_step", "START")
    try:
        lora_model.train()
        optim = torch.optim.AdamW(
            [p for p in lora_model.parameters() if p.requires_grad],
            lr=1.0e-4,
        )
        ids, labels, attn = _build_tiny_batch(tok, device, args.seq_len)
        _mps_sync()
        t_fwd = time.perf_counter()
        out = lora_model(input_ids=ids, attention_mask=attn)
        loss = _weighted_lm_loss(out.logits, labels)
        _mps_sync()
        forward_sec = round(time.perf_counter() - t_fwd, 2)

        t_bwd = time.perf_counter()
        loss.backward()
        _mps_sync()
        backward_sec = round(time.perf_counter() - t_bwd, 2)

        t_opt = time.perf_counter()
        optim.step()
        optim.zero_grad(set_to_none=True)
        _mps_sync()
        optimizer_sec = round(time.perf_counter() - t_opt, 2)

        # Also write a non-0B adapter to confirm the save path works under fp16
        scratch = Path("artifacts/training_scratch/round_01_mps_probe/")
        if scratch.exists():
            for f in scratch.iterdir():
                try: f.unlink()
                except IsADirectoryError: pass
        scratch.mkdir(parents=True, exist_ok=True)
        t_sv = time.perf_counter()
        lora_model.save_pretrained(str(scratch), safe_serialization=True)
        save_sec = round(time.perf_counter() - t_sv, 2)
        adapter = scratch / "adapter_model.safetensors"
        adapter_bytes = adapter.stat().st_size if adapter.exists() else 0

        probes_run.append({"id": "lora_one_step", "passed": adapter_bytes > 0,
                           "forward_sec": forward_sec, "backward_sec": backward_sec,
                           "optimizer_sec": optimizer_sec, "save_sec": save_sec,
                           "loss": round(float(loss.item()), 4),
                           "adapter_path": str(adapter),
                           "adapter_bytes": adapter_bytes,
                           "device": str(device), "dtype": str(dtype),
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_one_step", "PASS" if adapter_bytes > 0 else "FAIL",
                   forward_sec=forward_sec, backward_sec=backward_sec,
                   optimizer_sec=optimizer_sec, save_sec=save_sec,
                   adapter_bytes=adapter_bytes)
        if adapter_bytes <= 0:
            return finalize(all_passed=False,
                            last_failure_category="mps_forward_backward_or_oom_failure")
    except HardTimeout as e:
        probes_run.append({"id": "lora_one_step", "passed": False, "error": str(e),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_one_step", "FAIL", error="hard_timeout")
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")
    except Exception as e:
        probes_run.append({"id": "lora_one_step", "passed": False,
                           "error": repr(e), "trace": traceback.format_exc(),
                           "device": "mps", "dtype": args.dtype,
                           "seq_len": args.seq_len, "batch_size": args.batch_size})
        probe_line("lora_one_step", "FAIL", error=type(e).__name__)
        return finalize(all_passed=False,
                        last_failure_category="mps_forward_backward_or_oom_failure")

    in_progress = None
    signal.alarm(0)
    return finalize(all_passed=True, last_failure_category=None)


if __name__ == "__main__":
    raise SystemExit(main())

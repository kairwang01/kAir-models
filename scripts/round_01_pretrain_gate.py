"""Round-1 PRE-TRAIN acceptance gate — v2 (instrumented, MPS-enforced).

Carryover from pretrain_gate_incident_001:
  1. NO upstream pipe buffering — log to a real file directly.
  2. PYTHONUNBUFFERED=1 (also python3 -u) for line-flushed stdio.
  3. PYTORCH_ENABLE_MPS_FALLBACK=0 BEFORE any `import torch` — silent CPU
     fallback becomes a raised NotImplementedError.
  4. Hard MPS gate: torch.backends.mps.is_available() False  =>  FAIL.
  5. Selected device + first-param device + LoRA trainable count printed up front.
  6. Per-stage timings: forward / backward / optimizer / save.
  7. Hard wall-clock timeout = 1200 s via SIGALRM.
  8. failure_category vocab is CLOSED:
       import_dependency_failure
       model_load_failure
       lora_attach_failure
       mps_forward_backward_or_oom_failure
  9. NO trainer-source modification. Only this harness is rewritten.

This script does NOT call lora_round.train(). It re-uses the exposed primitives
(load_recipe, load_base_and_lora) and re-implements the 1-step inline so each
stage can be timed and synchronized on MPS.
"""
from __future__ import annotations

import os
# These two MUST happen before `import torch` anywhere in the process.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import argparse
import json
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPORT_PATH = Path("artifacts/reports/training/round_01_pretrain_gate_report.json")
LOG_PATH    = Path("artifacts/reports/training/round_01_pretrain_gate.log")

FAIL_CATEGORIES = (
    "import_dependency_failure",
    "model_load_failure",
    "lora_attach_failure",
    "mps_forward_backward_or_oom_failure",
)

_STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def diag(msg: str) -> None:
    print(f"[diag] {msg}", flush=True)


def gate_line(msg: str) -> None:
    print(f"[gate] {msg}", flush=True)


class HardTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise HardTimeout("hard 20-min wall-clock exceeded")


def _write_report(*, verdict: str, failure_category: str | None,
                  checks: list[dict[str, Any]],
                  selected_device: str | None,
                  adapter_path: str | None,
                  adapter_bytes: int | None) -> None:
    if failure_category is not None and failure_category not in FAIL_CATEGORIES:
        raise ValueError(f"failure_category {failure_category!r} not in closed vocab")
    report = {
        "schema": "kAir_models.training.pretrain_gate_report/v2",
        "started_at_utc": _STARTED_AT,
        "finished_at_utc": _now_iso(),
        "verdict": verdict,
        "round_1_ready": "yes" if verdict == "PASS" else "no",
        "failure_category": failure_category,
        "failure_category_vocab": list(FAIL_CATEGORIES),
        "selected_device": selected_device,
        "adapter_path": adapter_path,
        "adapter_bytes": adapter_bytes,
        "checks_total": 6,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    gate_line(f"verdict={verdict} failure_category={failure_category} -> {REPORT_PATH}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--scratch-dir",
                    default="artifacts/training_scratch/round_01_dry_run/")
    ap.add_argument("--hard-timeout-sec", type=int, default=1200)
    args = ap.parse_args(argv)

    diag(f"started_at_utc={_STARTED_AT}")
    diag(f"PYTORCH_ENABLE_MPS_FALLBACK={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}")
    diag(f"hard_timeout_sec={args.hard_timeout_sec}")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(args.hard_timeout_sec)

    checks: list[dict[str, Any]] = []
    selected_device: str | None = None
    adapter_path: str | None = None
    adapter_bytes: int | None = None

    # ---------- check 1: trainer imports ----------
    try:
        t0 = time.perf_counter()
        import torch
        diag(f"torch={torch.__version__}")
        diag(f"torch.backends.mps.is_available={torch.backends.mps.is_available()}")
        from kair_models.training import lora_round, pack_data, runtime_weights  # noqa: F401
        from kair_models.training.lora_round import (
            load_recipe, load_base_and_lora,
            _MixtureStream, _collate, _weighted_lm_loss,
        )
        dt = round(time.perf_counter() - t0, 2)
        checks.append({"id": "trainer_imports", "passed": True, "elapsed_sec": dt,
                       "torch_version": torch.__version__,
                       "mps_available": torch.backends.mps.is_available()})
        gate_line(f"trainer_imports: PASS ({dt}s)")
    except HardTimeout as e:
        checks.append({"id": "trainer_imports", "passed": False, "error": str(e)})
        _write_report(verdict="FAIL",
                      failure_category="mps_forward_backward_or_oom_failure",
                      checks=checks, selected_device=None,
                      adapter_path=None, adapter_bytes=None)
        return 124
    except Exception as e:
        checks.append({"id": "trainer_imports", "passed": False,
                       "error": repr(e), "trace": traceback.format_exc()})
        _write_report(verdict="FAIL",
                      failure_category="import_dependency_failure",
                      checks=checks, selected_device=None,
                      adapter_path=None, adapter_bytes=None)
        return 2

    # ---------- MPS hard gate ----------
    if not torch.backends.mps.is_available():
        checks.append({"id": "mps_available", "passed": False,
                       "error": "torch.backends.mps.is_available() == False; "
                                "Round-1 gate forbids silent CPU fallback."})
        _write_report(verdict="FAIL",
                      failure_category="mps_forward_backward_or_oom_failure",
                      checks=checks, selected_device=None,
                      adapter_path=None, adapter_bytes=None)
        return 3

    # ---------- check 2: base model loads on MPS ----------
    try:
        cfg = load_recipe(Path(args.recipe))
        cfg.device = "mps"          # FORCE — no auto-downgrade
        diag(f"forced_device=mps (overriding recipe.device={cfg.device!r})")
        t0 = time.perf_counter()
        model, tok, device = load_base_and_lora(cfg)
        load_sec = round(time.perf_counter() - t0, 2)
        selected_device = str(device)
        first_p = next(model.parameters())
        diag(f"selected_device={selected_device}")
        diag(f"first_param_device={first_p.device} dtype={first_p.dtype}")
        # quick MPS-residency check on a non-LoRA layer (LoRA params are fp32)
        any_base = next((p for p in model.base_model.parameters()
                         if not p.requires_grad), None)
        base_dev = str(any_base.device) if any_base is not None else "n/a"
        diag(f"base_model_first_frozen_param_device={base_dev}")
        if "mps" not in selected_device.lower() or "mps" not in base_dev.lower():
            raise RuntimeError(f"weights not on MPS — selected={selected_device} "
                               f"base={base_dev}; CPU fallback not allowed")
        checks.append({"id": "base_model_loads", "passed": True,
                       "load_sec": load_sec,
                       "selected_device": selected_device,
                       "first_param_device": str(first_p.device),
                       "first_param_dtype": str(first_p.dtype),
                       "base_frozen_param_device": base_dev})
        gate_line(f"base_model_loads: PASS ({load_sec}s on {selected_device})")
    except HardTimeout as e:
        checks.append({"id": "base_model_loads", "passed": False, "error": str(e)})
        _write_report(verdict="FAIL", failure_category="model_load_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=None, adapter_bytes=None)
        return 124
    except Exception as e:
        checks.append({"id": "base_model_loads", "passed": False,
                       "error": repr(e), "trace": traceback.format_exc()})
        _write_report(verdict="FAIL", failure_category="model_load_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=None, adapter_bytes=None)
        return 2

    # ---------- check 3: LoRA attached + trainable param count ----------
    try:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        if n_train == 0:
            raise RuntimeError("zero trainable parameters after LoRA attach")
        pct = round(100.0 * n_train / n_total, 4)
        checks.append({"id": "lora_attached", "passed": True,
                       "trainable_params": int(n_train),
                       "total_params": int(n_total),
                       "trainable_pct": pct})
        diag(f"trainable_params={n_train} total_params={n_total} pct={pct}")
        gate_line(f"lora_attached: PASS (trainable={n_train})")
    except Exception as e:
        checks.append({"id": "lora_attached", "passed": False,
                       "error": repr(e), "trace": traceback.format_exc()})
        _write_report(verdict="FAIL", failure_category="lora_attach_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=None, adapter_bytes=None)
        return 2

    # ---------- check 4: train manifests exist ----------
    try:
        manifests: list[dict[str, Any]] = []
        all_ok = True
        for s in cfg.sources:
            mp = Path(s.manifest_path)
            if not mp.exists():
                manifests.append({"source_id": s.source_id, "manifest": str(mp),
                                  "exists": False})
                all_ok = False
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            manifests.append({"source_id": s.source_id, "manifest": str(mp),
                              "exists": True,
                              "total_rows": m["total_rows"], "n_shards": m["n_shards"]})
        checks.append({"id": "train_manifests_exist", "passed": all_ok,
                       "sources": manifests})
        gate_line(f"train_manifests_exist: {'PASS' if all_ok else 'FAIL'}")
        if not all_ok:
            _write_report(verdict="FAIL", failure_category="import_dependency_failure",
                          checks=checks, selected_device=selected_device,
                          adapter_path=None, adapter_bytes=None)
            return 2
    except Exception as e:
        checks.append({"id": "train_manifests_exist", "passed": False,
                       "error": repr(e), "trace": traceback.format_exc()})
        _write_report(verdict="FAIL", failure_category="import_dependency_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=None, adapter_bytes=None)
        return 2

    # ---------- check 5: real 1-step forward + backward + optimizer + save ----------
    scratch = Path(args.scratch_dir).resolve()
    if scratch.exists():
        for f in scratch.iterdir():
            try:
                f.unlink()
            except IsADirectoryError:
                pass
    scratch.mkdir(parents=True, exist_ok=True)

    try:
        diag("building mixture stream (loads all rows into memory)")
        t0 = time.perf_counter()
        stream = _MixtureStream(cfg.sources, tok, cfg.max_seq_len, seed=cfg.seed)
        it = iter(stream)
        batch = [next(it) for _ in range(cfg.micro_batch)]
        col = _collate(batch, pad_id=tok.pad_token_id)
        diag(f"build_batch_sec={round(time.perf_counter()-t0,2)} "
             f"input_ids_shape={tuple(col['input_ids'].shape)}")
        input_ids = col["input_ids"].to(device)
        labels    = col["labels"].to(device)
        attn      = col["attention_mask"].to(device)
        sw        = col["sample_weights"].to(device)
        optim = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
        )

        model.train()
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

        t_fwd = time.perf_counter()
        out = model(input_ids=input_ids, attention_mask=attn)
        loss = _weighted_lm_loss(out.logits, labels, sw)
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        forward_sec = round(time.perf_counter() - t_fwd, 2)
        loss_val = float(loss.detach().item())
        diag(f"forward_done loss={loss_val:.4f} forward_sec={forward_sec}")

        t_bwd = time.perf_counter()
        loss.backward()
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        backward_sec = round(time.perf_counter() - t_bwd, 2)
        diag(f"backward_done backward_sec={backward_sec}")

        t_opt = time.perf_counter()
        optim.step()
        optim.zero_grad(set_to_none=True)
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        optimizer_sec = round(time.perf_counter() - t_opt, 2)
        diag(f"optimizer_step_done optimizer_sec={optimizer_sec}")

        t_save = time.perf_counter()
        model.save_pretrained(str(scratch), safe_serialization=True)
        src = scratch / "adapter_model.safetensors"
        dst = scratch / "adapter.safetensors"
        if src.exists():
            if dst.exists():
                dst.unlink()
            src.rename(dst)
        save_sec = round(time.perf_counter() - t_save, 2)
        adapter_path = str(dst)
        adapter_bytes = dst.stat().st_size if dst.exists() else 0
        diag(f"save_done save_sec={save_sec} adapter_bytes={adapter_bytes}")

        checks.append({"id": "one_step_dry_run", "passed": True,
                       "loss": round(loss_val, 4),
                       "forward_sec": forward_sec,
                       "backward_sec": backward_sec,
                       "optimizer_sec": optimizer_sec,
                       "save_sec": save_sec})
        checks.append({"id": "non_zero_byte_checkpoint",
                       "passed": adapter_bytes > 0,
                       "adapter_path": adapter_path,
                       "bytes": adapter_bytes})
        if adapter_bytes <= 0:
            _write_report(verdict="FAIL",
                          failure_category="mps_forward_backward_or_oom_failure",
                          checks=checks, selected_device=selected_device,
                          adapter_path=adapter_path, adapter_bytes=adapter_bytes)
            return 4
        gate_line(f"one_step_dry_run + non_zero_byte_checkpoint: PASS "
                  f"(fwd={forward_sec}s bwd={backward_sec}s opt={optimizer_sec}s "
                  f"adapter_bytes={adapter_bytes})")
    except HardTimeout as e:
        checks.append({"id": "one_step_dry_run", "passed": False, "error": str(e)})
        _write_report(verdict="FAIL",
                      failure_category="mps_forward_backward_or_oom_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=adapter_path, adapter_bytes=adapter_bytes)
        return 124
    except Exception as e:
        checks.append({"id": "one_step_dry_run", "passed": False,
                       "error": repr(e), "trace": traceback.format_exc()})
        _write_report(verdict="FAIL",
                      failure_category="mps_forward_backward_or_oom_failure",
                      checks=checks, selected_device=selected_device,
                      adapter_path=adapter_path, adapter_bytes=adapter_bytes)
        return 4

    signal.alarm(0)
    _write_report(verdict="PASS", failure_category=None, checks=checks,
                  selected_device=selected_device,
                  adapter_path=adapter_path, adapter_bytes=adapter_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

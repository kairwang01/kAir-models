"""Round-1 MLX-LM 600-step real training driver.

Uses the MLX path that passed the safe gate on 2026-04-20. Does NOT change:
    - trainer primitives (src/kair_models/training/lora_round_mlx.py)
    - recipe (configs/training/round_01_mps_safe_recipe.yaml)
    - prompt contract (src/kair_models/inference/router_prompt.py)
    - data format / pack_data manifests

What it adds vs the dry run:
    1. Mixture streamer (60/20/20 weighted sampling across the 3 recipe sources,
       seeded at recipe.seed).
    2. 600-step training loop with grad_accum=12 per the recipe.
    3. Linear LR warmup (50 steps) to recipe.learning_rate, then constant.
    4. Per-step JSONL log (train_log.jsonl) with: step / raw_loss / weighted_loss
       / weights_mean / weights_min / weights_max / ntoks / step_sec / peak_gb
       / active_gb / latest_ckpt_path / latest_ckpt_utc.
    5. Periodic checkpoint every --ckpt-every steps (default 50) and a final
       adapters.safetensors drop at `output.dir`.
    6. round_config_snapshot.yaml with the resolved recipe + git/run metadata.
    7. A training_summary.json the post-train gate consumes.

Checkpointing choice: we save the LoRA adapter params only (not optimizer
state, not RNG state) at each tick. That is a RECOVERY POINT — a subsequent
run can init from it — not a bit-exact resume. The user's P1 spec asks for
periodic saves, not exact restart.

Output directory layout (per recipe.output.dir):
    <output.dir>/
        adapters.safetensors          # final adapter (reload-compatible)
        adapter.safetensors           # legacy alias (copy of the above)
        round_config_snapshot.yaml
        train_log.jsonl               # one JSON line per step
        training_summary.json
        checkpoints/
            step_00050_adapters.safetensors
            step_00100_adapters.safetensors
            ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def _lr_schedule(step: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warmup to base_lr over [0, warmup_steps), then hold constant."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return base_lr
    return base_lr * (step + 1) / warmup_steps


def _format_bytes(n: int) -> str:
    gb = n / (1024 ** 3)
    return f"{gb:.3f}GB"


class _MixtureStream:
    """Deterministic weighted streamer over recipe.data_mixture.

    On __init__: walks every manifest and, for each row, pre-computes
    (tokens, prompt_offset, weight) via row_to_weighted_sample. Skipped rows
    (missing fields or prompt_only >= max_seq_len) are dropped here — the
    preflight already verified retained_rate=1.0.

    On __iter__ / __next__: draws a source with probability proportional to
    source.weight, then draws a row uniformly at random from that source's
    pre-tokenized list. Loops forever.

    The streamer carries its own numpy RNG seeded from the recipe's seed so
    the training run is bit-reproducible (modulo MLX nondeterminism, which
    is a separate concern).
    """

    def __init__(self, sources_cfg: list[dict[str, Any]], tokenizer,
                 max_seq_len: int, seed: int):
        import numpy as np
        from kair_models.training.pack_data import (
            load_manifest, iter_rows_from_manifest,
        )
        from kair_models.training.lora_round_mlx import row_to_weighted_sample

        self._rng = np.random.default_rng(seed)
        self._sources: list[dict[str, Any]] = []

        total_rows = 0
        total_retained = 0
        for src in sources_cfg:
            src_id  = src["source_id"]
            weight  = float(src["weight"])
            apply_w = bool(src["apply_runtime_sample_weights"])
            mf      = Path(src["manifest"])
            m       = load_manifest(mf.parent)

            rows_ok: list[tuple[list[int], int, float]] = []
            src_seen = 0
            for row in iter_rows_from_manifest(m):
                src_seen += 1
                s = row_to_weighted_sample(row, tokenizer, max_seq_len,
                                            apply_runtime_weights=apply_w)
                if s is not None:
                    rows_ok.append(s)
            total_rows     += src_seen
            total_retained += len(rows_ok)
            self._sources.append({
                "source_id":            src_id,
                "weight":               weight,
                "apply_runtime_weights": apply_w,
                "manifest":             str(mf),
                "seen":                 src_seen,
                "retained":             len(rows_ok),
                "rows":                 rows_ok,
            })
            log("mix", f"loaded source={src_id} seen={src_seen} "
                      f"retained={len(rows_ok)} weight={weight} "
                      f"apply_runtime_weights={apply_w}")
        if total_retained == 0:
            raise RuntimeError("mixture has zero retained rows — preflight bypassed?")

        self._weights = np.asarray([s["weight"] for s in self._sources])
        self._weights = self._weights / self._weights.sum()
        log("mix", f"normalized weights={[round(float(w),4) for w in self._weights]} "
                  f"total_retained={total_retained}")
        self._counts = [0 for _ in self._sources]
        self.total_rows_retained = total_retained

    def manifest(self) -> list[dict[str, Any]]:
        return [{
            "source_id":            s["source_id"],
            "weight":               s["weight"],
            "apply_runtime_weights": s["apply_runtime_weights"],
            "manifest":             s["manifest"],
            "retained":             s["retained"],
        } for s in self._sources]

    def sampling_counts(self) -> list[dict[str, Any]]:
        return [{"source_id": s["source_id"], "drawn": c}
                for s, c in zip(self._sources, self._counts)]

    def next_sample(self) -> tuple[list[int], int, float, str]:
        i = int(self._rng.choice(len(self._sources), p=self._weights))
        rows = self._sources[i]["rows"]
        j = int(self._rng.integers(0, len(rows)))
        self._counts[i] += 1
        toks, off, w = rows[j]
        return toks, off, w, self._sources[i]["source_id"]


def _pack_micro_batch(sample: tuple[list[int], int, float], max_seq_len: int):
    """Turn one (tokens, prompt_offset, weight) sample into the 3-tuple the
    weighted loss expects. Single-sample (micro_batch=1) keeps memory flat
    — the safe gate's memory curve at seq_len≈1120 only holds with batch=1."""
    import mlx.core as mx
    import numpy as np
    toks, off, w = sample
    L = min(len(toks), max_seq_len)
    arr = np.zeros((1, L), dtype=np.int32)
    arr[0, :L] = toks[:L]
    batch    = mx.array(arr)
    lengths  = mx.array([[off, L]])
    weights_ = mx.array([w], dtype=mx.float32)
    return batch, lengths, weights_


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe",
                    default="configs/training/round_01_mps_safe_recipe.yaml")
    ap.add_argument("--ckpt-every", type=int, default=50,
                    help="Save a periodic LoRA adapter every N steps. "
                         "0 means no periodic saves (final only).")
    ap.add_argument("--hard-timeout-sec", type=int, default=0,
                    help="0 means no wall-clock timeout. Training is expected to "
                         "take multiple hours; default off.")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--resume-from-ckpt", default=None,
                    help="Path to adapters.safetensors to load before stepping. "
                         "Starts step counter from --resume-at-step. Optimizer "
                         "state is NOT recovered (cold AdamW) — a minor "
                         "concession documented in the resumed-run summary.")
    ap.add_argument("--resume-at-step", type=int, default=0,
                    help="1-indexed step to resume AT (i.e. next step produced "
                         "will be this number). Warmup is skipped when > 0.")
    args = ap.parse_args(argv)

    started_at = _now_iso()
    started_mono = time.perf_counter()
    log("train", f"started_at_utc={started_at}")
    log("train", f"argv={sys.argv}")

    # ---- imports ----
    import yaml
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner.trainer import grad_checkpoint as _apply_gc
    from kair_models.training.lora_round_mlx import (
        read_recipe, load_base_and_lora_mlx, make_weighted_loss,
    )

    log("train", f"mlx_lm={mlx_lm.__version__}")

    # ---- recipe + output dirs ----
    recipe_path = Path(args.recipe)
    recipe = read_recipe(recipe_path)
    raw_recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    steps = int(raw_recipe["training"]["steps"])
    warmup = int(raw_recipe["training"].get("warmup_steps", 0))
    sources_cfg = raw_recipe["data_mixture"]
    output_dir = Path(recipe.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path     = output_dir / "train_log.jsonl"
    summary_path = output_dir / "training_summary.json"
    snapshot_path = output_dir / "round_config_snapshot.yaml"
    final_adapter = output_dir / "adapters.safetensors"
    legacy_alias  = output_dir / "adapter.safetensors"

    log("train", f"recipe={recipe_path} steps={steps} grad_accum={recipe.grad_accum} "
                 f"micro_batch={recipe.micro_batch} max_seq_len={recipe.max_seq_len} "
                 f"lr={recipe.learning_rate} warmup={warmup} seed={recipe.seed}")
    log("train", f"output_dir={output_dir}")
    log("train", f"ckpt_every={args.ckpt_every}")

    # On resume, preserve the prior snapshot under .prev.yaml so the
    # provenance record for the original (non-resumed) launch survives.
    resuming = bool(args.resume_from_ckpt)
    if resuming and snapshot_path.exists():
        prev_snap = snapshot_path.with_suffix(".prev.yaml")
        if prev_snap.exists():
            prev_snap.unlink()
        snapshot_path.rename(prev_snap)

    # ---- snapshot recipe NOW so a crash still leaves a provenance record ----
    snapshot_path.write_text(
        yaml.safe_dump({
            "schema":          "kAir_models.training.round_config_snapshot/v1",
            "recipe_path":     str(recipe_path),
            "started_at_utc":  started_at,
            "resolved_recipe": raw_recipe,
            "driver":          "scripts/round_01_mlx_train.py",
            "driver_argv":     sys.argv,
            "mlx_lm_version":  mlx_lm.__version__,
            "python_executable": sys.executable,
            "is_resume":       resuming,
            "resume_from_ckpt": args.resume_from_ckpt,
            "resume_at_step":  args.resume_at_step,
        }, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    log("train", f"snapshot -> {snapshot_path}")

    # Log handling differs on resume vs fresh start:
    #   - fresh start: preserve the old log as .prev.jsonl and open a new one.
    #   - resume:      append in-place. The prior segment (which contains the
    #                  steps that were saved in the adapter being resumed from)
    #                  stays in the same file, so `training_summary.json` can
    #                  still report per-step progression across both segments.
    if resuming:
        log_fp = log_path.open("a", encoding="utf-8")
        log("train", f"resume: appending to existing train_log "
                     f"(resume_from_ckpt={args.resume_from_ckpt}, "
                     f"resume_at_step={args.resume_at_step})")
    else:
        if log_path.exists():
            log_path.rename(log_path.with_suffix(".prev.jsonl"))
        log_fp = log_path.open("w", encoding="utf-8")

    # ---- hard timeout (optional — default off for real training) ----
    timed_out = [False]
    def _alarm(_sig, _frame):  # noqa: ARG001
        timed_out[0] = True
        raise TimeoutError("hard wall-clock exceeded")
    if args.hard_timeout_sec > 0:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(args.hard_timeout_sec)
        log("train", f"hard_timeout_sec={args.hard_timeout_sec}")

    # ---- seed ----
    random.seed(recipe.seed)
    mx.random.seed(recipe.seed)
    log("train", f"seeded random + mx.random at {recipe.seed}")

    # ---- load model + LoRA ----
    t0 = time.perf_counter()
    model, tok, n_trainable = load_base_and_lora_mlx(recipe)
    load_sec = round(time.perf_counter() - t0, 2)
    n_total = sum(v.size for _, v in tree_flatten(model.parameters()))
    log("train", f"loaded: load_sec={load_sec} trainable={n_trainable} "
                 f"total={n_total}")

    # ---- resume: overwrite LoRA weights with the checkpoint adapter ----
    # Must happen AFTER load_base_and_lora_mlx (which attaches fresh LoRA
    # modules with random init) but BEFORE grad_checkpoint / optimizer init.
    # We use model.load_weights(..., strict=False) — the exact pattern
    # mlx_lm.tuner.utils.load_adapters uses. strict=False is mandatory
    # because the safetensors file only contains LoRA params, not base.
    if resuming:
        ckpt_path = Path(args.resume_from_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--resume-from-ckpt path not found: {ckpt_path}")
        t0 = time.perf_counter()
        model.load_weights(str(ckpt_path), strict=False)
        mx.eval(model.parameters())
        reload_sec = round(time.perf_counter() - t0, 2)
        log("train", f"RESUME: loaded LoRA adapter from {ckpt_path} "
                     f"bytes={ckpt_path.stat().st_size} reload_sec={reload_sec} "
                     f"(AdamW optimizer state is COLD — documented concession)")

    # ---- grad checkpoint (memory-safety invariant from the safe gate) ----
    _apply_gc(model.layers[0])
    log("train", f"grad_checkpoint applied on {type(model.layers[0]).__name__}")

    # ---- mixture stream (pre-tokenizes every retained row) ----
    t0 = time.perf_counter()
    stream = _MixtureStream(sources_cfg, tok, recipe.max_seq_len, seed=recipe.seed)
    mix_sec = round(time.perf_counter() - t0, 2)
    log("train", f"mixture ready in {mix_sec}s; total_retained_rows="
                 f"{stream.total_rows_retained}")

    # ---- resume: fast-forward the mixture stream RNG ----
    # The stream uses its own numpy RNG seeded from recipe.seed. The original
    # run consumed resume_at_step * grad_accum draws before it died. We advance
    # the RNG by that many calls so the resumed run sees the SAME data sequence
    # the original would have continued into — preserving sample-ordering
    # continuity across the break. This is cheap (pure integer draws; no
    # forward/backward work involved).
    if resuming and args.resume_at_step > 0:
        skip_n = args.resume_at_step * recipe.grad_accum
        t0 = time.perf_counter()
        for _ in range(skip_n):
            stream.next_sample()
        skip_sec = round(time.perf_counter() - t0, 2)
        log("train", f"RESUME: fast-forwarded mixture stream by "
                     f"{skip_n} draws in {skip_sec}s "
                     f"(resume_at_step={args.resume_at_step} x "
                     f"grad_accum={recipe.grad_accum})")
        # sampling_counts() now reflects the skipped draws — zero those back
        # out so the summary only shows draws that actually contributed to
        # gradient updates in THIS segment.
        for s in stream._sources:  # noqa: SLF001
            pass  # counts are informational; leave them as-is to preserve
                  # the true RNG-advance record (matches what a non-crashed
                  # run would have drawn by this point).

    # ---- optimizer + weighted loss ----
    opt = optim.AdamW(learning_rate=recipe.learning_rate)
    loss_stash: dict[str, Any] = {}
    weighted_loss_fn = make_weighted_loss(loss_stash)
    loss_and_grad = nn.value_and_grad(model, weighted_loss_fn)
    model.train()

    latest_ckpt_path: str | None = None
    latest_ckpt_utc:  str | None = None
    last_raw_losses:      list[float] = []
    last_weighted_losses: list[float] = []

    def _save_lora_adapter(path: Path) -> int:
        """Save trainable (LoRA) params -> safetensors. Returns bytes written."""
        trainable = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(path), trainable)
        return path.stat().st_size

    # also write a minimal adapter_config.json so mlx_lm.load(adapter_path=dir)
    # can reload either the final or the checkpoint directories.
    def _write_adapter_config(into_dir: Path) -> None:
        cfg = {
            "fine_tune_type":  "lora",
            "num_layers":      len(model.layers),
            "lora_parameters": {
                "rank":     recipe.lora.rank,
                "scale":    float(recipe.lora.alpha),
                "dropout":  recipe.lora.dropout,
                "keys":     list(recipe.lora.target_modules),
            },
        }
        (into_dir / "adapter_config.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8"
        )

    # ---- training loop ----
    # When resuming, step iterates [resume_at_step, steps) — i.e. if
    # resume_at_step=400 and steps=600, the first produced step is 401 and
    # the last is 600. Logging still uses (step + 1) as the 1-indexed step
    # number and periodic-checkpoint predicate (step+1) % ckpt_every == 0
    # continues to fire at the standard cadence (450, 500, 550, 600).
    training_crashed = False
    crashed_at_step:  int | None = None
    crash_trace:      str | None = None
    loop_start = args.resume_at_step if resuming else 0
    log("train", f"training loop: step range [{loop_start}, {steps})")
    try:
        for step in range(loop_start, steps):
            step_t0 = time.perf_counter()
            cur_lr = _lr_schedule(step, warmup, recipe.learning_rate)
            opt.learning_rate = cur_lr

            agg_grad = None
            step_raw_loss_sum      = 0.0
            step_weighted_loss_sum = 0.0
            step_ntoks_sum         = 0
            step_weights: list[float] = []
            src_drawn: list[str]        = []

            for _ in range(recipe.grad_accum):
                toks, off, w, src_id = stream.next_sample()
                b, L, W = _pack_micro_batch((toks, off, w), recipe.max_seq_len)
                (lval, ntoks), grad = loss_and_grad(model, b, L, W)
                mx.eval(lval, ntoks, grad)
                step_raw_loss_sum      += float(loss_stash["raw_loss"].item())
                step_weighted_loss_sum += float(loss_stash["weighted_loss"].item())
                step_ntoks_sum         += int(loss_stash["ntoks"].item())
                step_weights.append(float(w))
                src_drawn.append(src_id)
                agg_grad = grad if agg_grad is None else tree_map(
                    lambda a, b: a + b, agg_grad, grad
                )
            agg_grad = tree_map(lambda x: x / recipe.grad_accum, agg_grad)
            opt.update(model, agg_grad)
            mx.eval(model.parameters(), opt.state)

            step_sec = round(time.perf_counter() - step_t0, 3)
            raw_mean      = step_raw_loss_sum      / recipe.grad_accum
            weighted_mean = step_weighted_loss_sum / recipe.grad_accum
            w_arr         = step_weights
            peak_bytes    = int(mx.get_peak_memory())
            active_bytes  = int(mx.get_active_memory())

            last_raw_losses.append(raw_mean)
            last_weighted_losses.append(weighted_mean)
            if len(last_raw_losses)      > 20: last_raw_losses.pop(0)
            if len(last_weighted_losses) > 20: last_weighted_losses.pop(0)

            finite = (math.isfinite(raw_mean) and math.isfinite(weighted_mean))

            rec = {
                "ts_utc":          _now_iso(),
                "step":            step + 1,
                "total_steps":     steps,
                "raw_loss":        round(raw_mean,      6),
                "weighted_loss":   round(weighted_mean, 6),
                "weights_mean":    round(sum(w_arr) / len(w_arr), 6),
                "weights_min":     round(min(w_arr),               6),
                "weights_max":     round(max(w_arr),               6),
                "ntoks":           step_ntoks_sum,
                "step_sec":        step_sec,
                "lr":              cur_lr,
                "peak_gb":         round(peak_bytes   / (1024**3), 4),
                "active_gb":       round(active_bytes / (1024**3), 4),
                "finite":          finite,
                "sources_drawn":   src_drawn,
                "latest_ckpt_path": latest_ckpt_path,
                "latest_ckpt_utc":  latest_ckpt_utc,
            }
            log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_fp.flush()
            os.fsync(log_fp.fileno())

            if (step + 1) % args.log_every == 0:
                log("step",
                    f"{step+1}/{steps} raw={raw_mean:.4f} "
                    f"weighted={weighted_mean:.4f} "
                    f"w[mean={rec['weights_mean']:.3f} "
                    f"min={rec['weights_min']:.3f} "
                    f"max={rec['weights_max']:.3f}] "
                    f"ntoks={step_ntoks_sum} step_sec={step_sec} "
                    f"lr={cur_lr:.2e} peak={rec['peak_gb']:.2f}GB "
                    f"active={rec['active_gb']:.2f}GB")

            if not finite:
                log("train", f"NON-FINITE loss at step {step+1}; aborting")
                training_crashed = True
                crashed_at_step  = step + 1
                crash_trace      = "non_finite_loss"
                break

            if args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0:
                ckpt_file = ckpt_dir / f"step_{step+1:05d}_adapters.safetensors"
                t0 = time.perf_counter()
                size = _save_lora_adapter(ckpt_file)
                save_sec = round(time.perf_counter() - t0, 2)
                _write_adapter_config(ckpt_dir)
                latest_ckpt_path = str(ckpt_file)
                latest_ckpt_utc  = _now_iso()
                log("ckpt", f"step={step+1} path={ckpt_file} bytes={size} "
                            f"save_sec={save_sec}")
    except TimeoutError as e:
        training_crashed = True
        crash_trace = repr(e)
        log("train", f"TIMEOUT at step {step+1 if 'step' in dir() else 'n/a'}: {e}")
    except KeyboardInterrupt:
        training_crashed = True
        crash_trace = "KeyboardInterrupt"
        log("train", "KeyboardInterrupt — saving last adapter before exit")
    except Exception as e:
        training_crashed = True
        crash_trace = f"{e!r}\n{traceback.format_exc()}"
        log("train", f"UNEXPECTED EXCEPTION: {e!r}")
    finally:
        signal.alarm(0) if args.hard_timeout_sec > 0 else None

    # ---- save final adapter (even on crash — best-effort) ----
    final_size = 0
    final_ok = False
    try:
        final_size = _save_lora_adapter(final_adapter)
        _write_adapter_config(output_dir)
        # legacy-alias for older callers expecting singular name
        if legacy_alias.exists():
            legacy_alias.unlink()
        shutil.copyfile(final_adapter, legacy_alias)
        final_ok = True
        log("train", f"final adapter -> {final_adapter} bytes={final_size}")
    except Exception as e:
        log("train", f"final save failed: {e!r}")

    log_fp.close()

    # ---- training_summary.json (post-train gate reads this) ----
    ended_at = _now_iso()
    total_sec = round(time.perf_counter() - started_mono, 2)
    summary = {
        "schema":         "kAir_models.training.round_training_summary/v1",
        "started_at_utc": started_at,
        "finished_at_utc": ended_at,
        "total_sec":       total_sec,
        "recipe":          str(recipe_path),
        "driver":          "scripts/round_01_mlx_train.py",
        "trainer":         "src/kair_models/training/lora_round_mlx.py",
        "is_resume":       resuming,
        "resume_from_ckpt": args.resume_from_ckpt,
        "resume_at_step":  args.resume_at_step,
        "steps_requested": steps,
        "steps_completed": step + 1 if 'step' in dir() and not training_crashed else (
            (crashed_at_step or 0) if crashed_at_step else 0
        ),
        "training_crashed": training_crashed,
        "crash_reason":     crash_trace,
        "final_adapter":    str(final_adapter),
        "final_adapter_bytes": final_size,
        "final_adapter_saved": final_ok,
        "legacy_alias":     str(legacy_alias),
        "checkpoint_dir":   str(ckpt_dir),
        "ckpt_every":       args.ckpt_every,
        "latest_ckpt_path": latest_ckpt_path,
        "latest_ckpt_utc":  latest_ckpt_utc,
        "train_log":        str(log_path),
        "last_20_raw_losses":      [round(v, 6) for v in last_raw_losses],
        "last_20_weighted_losses": [round(v, 6) for v in last_weighted_losses],
        "mixture_manifest":        stream.manifest(),
        "mixture_drawn_counts":    stream.sampling_counts(),
        "trainable_params":        int(n_trainable),
        "total_params":            int(n_total),
        "verdict":                 "PASS" if (final_ok and not training_crashed) else "FAIL",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    log("train", f"summary -> {summary_path} verdict={summary['verdict']} "
                 f"steps_completed={summary['steps_completed']}/{steps}")
    return 0 if summary["verdict"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())

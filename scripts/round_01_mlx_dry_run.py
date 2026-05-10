"""Round-1 MLX-LM 1-step dry-run.

Equivalent to a `one_step_dry_run` check but on the MLX path:

    1. load Qwen3.5-0.8B via mlx_lm.load (Metal-native, no PyTorch MPS)
    2. attach LoRA via mlx_lm.tuner.utils.linear_to_lora_layers
    3. eat ONE real packed-shard row (synthetic_easy[0]) via the SAME
       router_prompt.build_messages used by the PyTorch path
    4. run 1 step of forward + backward + optimizer + adapter save
    5. verify adapter file exists, non-0B, finite loss
    6. reload the adapter via mlx_lm.load(adapter_path=...) — round-trip check
    7. emit a JSON report

Output:
    - adapter at: artifacts/training_scratch/round_01_mlx_dry_run/adapter.safetensors
    - report at:  artifacts/reports/training/round_01_mlx_dry_run_report.json

This script does NOT touch:
    - data manifests
    - prompt builder
    - runtime weights
    - eval / gate configs
    - any production checkpoint dir
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


REPORT_PATH = Path("artifacts/reports/training/round_01_mlx_dry_run_report.json")
SCRATCH_DIR = Path("artifacts/training_scratch/round_01_mlx_dry_run")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def diag(msg: str) -> None:
    print(f"[diag] {msg}", flush=True)


def step_line(msg: str) -> None:
    print(f"[mlx] {msg}", flush=True)


class HardTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise HardTimeout("hard wall-clock exceeded")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe",
                    default="configs/training/round_01_mps_safe_recipe.yaml")
    ap.add_argument("--manifest",
                    default="data/processed/synthetic/easy/manifest.json")
    ap.add_argument("--hard-timeout-sec", type=int, default=600)
    # Dry-run-only override. The safe recipe pins max_seq_len=512 (frozen
    # contract — not editable here), but the actual SYSTEM+USER prompt for
    # this dataset is ~1046 tokens; 512 truncates every row to None at
    # `row_to_chat_tokens`. We override locally for the dry run only; the
    # recipe file is untouched. Real Round-1 training will need a recipe-side
    # decision on max_seq_len.
    ap.add_argument("--dry-run-max-seq-len", type=int, default=1536,
                    help="Override max_seq_len for the dry run only. "
                         "Recipe file is not modified.")
    args = ap.parse_args(argv)

    started_at = _now_iso()
    diag(f"started_at_utc={started_at}")
    diag(f"hard_timeout_sec={args.hard_timeout_sec}")
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(args.hard_timeout_sec)

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema":          "kAir_models.training.mlx_dry_run_report/v1",
        "started_at_utc":  started_at,
        "verdict":         "FAIL",
        "stage_reached":   None,
        "files_modified":  [
            "src/kair_models/training/lora_round_mlx.py",   # new module
            "scripts/round_01_mlx_dry_run.py",              # this script
        ],
    }

    def write_report(extra: dict[str, Any] | None = None) -> None:
        report["finished_at_utc"] = _now_iso()
        if extra:
            report.update(extra)
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        step_line(f"report -> {REPORT_PATH}")

    # ---- stage 0: imports ----
    try:
        report["stage_reached"] = "imports"
        import mlx
        import mlx.core as mx
        import mlx.optimizers as optim
        import mlx_lm
        from mlx_lm.tuner.trainer import (
            train, TrainingArgs, TrainingCallback, default_loss, iterate_batches,
        )
        diag(f"mlx_lm={mlx_lm.__version__}")
        from kair_models.training.lora_round_mlx import (
            read_recipe, load_base_and_lora_mlx, row_to_chat_tokens,
            SingleSampleDataset, row_to_weighted_sample,
            WeightedSampleDataset, iterate_weighted_batches,
            make_weighted_loss,
        )
        from kair_models.training.pack_data import (
            load_manifest, iter_rows_from_manifest,
        )
        report["mlx_lm_version"] = mlx_lm.__version__
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "import_dependency_failure"})
        return 2

    # ---- stage 1: read recipe + load model + LoRA ----
    try:
        report["stage_reached"] = "load_base_and_lora"
        recipe = read_recipe(Path(args.recipe))
        diag(f"recipe.base_model_path={recipe.base_model_path}")
        diag(f"recipe.lora rank={recipe.lora.rank} alpha={recipe.lora.alpha} "
             f"dropout={recipe.lora.dropout} targets={recipe.lora.target_modules}")
        diag(f"recipe.max_seq_len={recipe.max_seq_len} micro_batch={recipe.micro_batch} "
             f"lr={recipe.learning_rate}")
        effective_max_seq_len = max(recipe.max_seq_len, args.dry_run_max_seq_len)
        diag(f"dry_run.effective_max_seq_len={effective_max_seq_len} "
             f"(recipe={recipe.max_seq_len}, override={args.dry_run_max_seq_len})")
        report["recipe_max_seq_len"]    = recipe.max_seq_len
        report["dry_run_max_seq_len"]   = args.dry_run_max_seq_len
        report["effective_max_seq_len"] = effective_max_seq_len
        t0 = time.perf_counter()
        model, tok, n_trainable = load_base_and_lora_mlx(recipe)
        load_sec = round(time.perf_counter() - t0, 2)
        n_total = sum(v.size for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(
            model.parameters()))
        report["load_sec"] = load_sec
        report["trainable_params"] = int(n_trainable)
        report["total_params"] = int(n_total)
        report["trainable_pct"] = round(100.0 * n_trainable / n_total, 4)
        step_line(f"loaded+attached: load_sec={load_sec} trainable={n_trainable} "
                  f"total={n_total} pct={report['trainable_pct']}")
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "load_or_lora_failure"})
        return 2

    # ---- stage 2: build 2-row weighted dataset from real manifest + prompt builder ----
    # We pull one row from each of two sources: (1) synthetic_easy (weight=1.0,
    # apply_runtime_weights=False per recipe) and (2) runtime_enriched_v1
    # (apply_runtime_weights=True, so the frozen Round-1 weight map applies).
    # This gives the dry run a real weight-mix batch — not a toy all-1.0 input.
    try:
        report["stage_reached"] = "build_dataset"
        synthetic_manifest = Path("data/processed/synthetic/easy/manifest.json")
        runtime_manifest   = Path("data/processed/runtime/runtime_enriched_v1/manifest.json")

        samples: list[tuple[list[int], int, float]] = []

        # source 1 — synthetic_easy, weights disabled
        m1 = load_manifest(synthetic_manifest.parent)
        for row in iter_rows_from_manifest(m1):
            s = row_to_weighted_sample(row, tok, effective_max_seq_len,
                                        apply_runtime_weights=False)
            if s is not None:
                samples.append(s)
                break

        # source 2 — runtime_enriched_v1, weights enabled
        m2 = load_manifest(runtime_manifest.parent)
        for row in iter_rows_from_manifest(m2):
            s = row_to_weighted_sample(row, tok, effective_max_seq_len,
                                        apply_runtime_weights=True)
            if s is not None:
                samples.append(s)
                break

        if len(samples) < 2:
            raise RuntimeError(
                f"could not build 2 weighted samples "
                f"(got {len(samples)}, effective_max_seq_len={effective_max_seq_len})"
            )

        sample_infos = []
        for (toks, off, w) in samples:
            sample_infos.append({
                "seq_len":       len(toks),
                "prompt_offset": off,
                "completion":    len(toks) - off,
                "weight":        round(w, 4),
            })
            diag(f"sample seq_len={len(toks)} prompt_offset={off} "
                 f"completion_len={len(toks)-off} weight={w}")
        dataset = WeightedSampleDataset(samples)
        report["samples"]             = sample_infos
        # First sample metadata retained for schema compat with prior reports.
        report["sample_seq_len"]      = sample_infos[0]["seq_len"]
        report["sample_prompt_off"]   = sample_infos[0]["prompt_offset"]
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "dataset_failure"})
        return 2

    # ---- stage 3: configure optimizer + training args + capture callback ----
    try:
        report["stage_reached"] = "configure_train"
        # mlx_lm.load(adapter_path=<dir>) hard-codes the filename
        # "adapters.safetensors" (plural) in
        # mlx_lm.tuner.utils.load_adapters — match that exactly.
        adapter_file = SCRATCH_DIR / "adapters.safetensors"
        if adapter_file.exists():
            adapter_file.unlink()
        # also clear any stale per-iter checkpoints + synthesized config from
        # a previous run so this is a clean dry-run
        for stale in SCRATCH_DIR.glob("*_adapters.safetensors"):
            stale.unlink()
        stale_cfg = SCRATCH_DIR / "adapter_config.json"
        if stale_cfg.exists():
            stale_cfg.unlink()
        stale_single = SCRATCH_DIR / "adapter.safetensors"
        if stale_single.exists():
            stale_single.unlink()
        opt = optim.AdamW(learning_rate=recipe.learning_rate)

        # Stash dict the weighted loss writes on each call. Values are
        # mx.array (lazy) until mx.eval runs.
        loss_stash: dict[str, Any] = {}
        weighted_loss_fn = make_weighted_loss(loss_stash)
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "configure_failure"})
        return 2

    # ---- stage 4: run 1 weighted step (manual grad accumulation) ----
    # We do NOT use mlx_lm.tuner.trainer.train() here because:
    #   (a) at seq_len ~1120 batching >1 OOMs Metal even with grad_checkpoint,
    #       so the only viable path is per-sample forward/backward with manual
    #       gradient accumulation and ONE optimizer update,
    #   (b) we need both the raw and the weighted loss observable on the
    #       same batch for the report — the trainer's callback only surfaces
    #       one scalar (its internal train_loss).
    # This is still "one step" in the step == one optimizer update sense the
    # user's directive requires.
    try:
        report["stage_reached"] = "one_step_train"
        import mlx.nn as nn
        from mlx.utils import tree_map

        step_line(f"training: iters=1 (manual grad-accum over "
                  f"{len(dataset)} weighted samples, single optimizer update)")

        # Enable gradient checkpointing on every LoRA-containing decoder layer
        # so activation memory stays flat. Equivalent of TrainingArgs
        # grad_checkpoint=True when using the stock trainer. mlx_lm's idiom:
        # call once with layers[0] — it monkey-patches type(layer).__call__,
        # which applies to every DecoderLayer instance (confirmed all 24
        # layers here share type `DecoderLayer`).
        from mlx_lm.tuner.trainer import grad_checkpoint as _apply_gc
        _apply_gc(model.layers[0])
        diag(f"grad_checkpoint applied on {type(model.layers[0]).__name__}")

        # One batch of size 1 per sample — memory footprint matches the
        # previously-proven single-sample run (~16 GB peak).
        batches = list(iterate_weighted_batches(
            dataset, batch_size=1, max_seq_length=effective_max_seq_len,
            loop=False,
        ))
        n_steps = len(batches)

        loss_and_grad = nn.value_and_grad(model, weighted_loss_fn)
        model.train()

        per_step: list[dict[str, Any]] = []
        agg_grad = None
        wall_t0 = time.perf_counter()
        t0 = time.perf_counter()
        for step_i, (b, L, W) in enumerate(batches):
            (lval, ntoks), grad = loss_and_grad(model, b, L, W)
            mx.eval(lval, ntoks, grad)  # materialize stash + grad
            per_step.append({
                "step":           step_i,
                "raw_loss":       round(float(loss_stash["raw_loss"].item()), 6),
                "weighted_loss":  round(float(loss_stash["weighted_loss"].item()), 6),
                "sample_weight":  round(float(W.tolist()[0]), 6),
                "ntoks":          int(loss_stash["ntoks"].item()),
            })
            step_line(
                f"step={step_i} raw={per_step[-1]['raw_loss']:.4f} "
                f"weighted={per_step[-1]['weighted_loss']:.4f} "
                f"weight={per_step[-1]['sample_weight']:.3f} "
                f"ntoks={per_step[-1]['ntoks']}"
            )
            agg_grad = grad if agg_grad is None else tree_map(
                lambda a, b: a + b, agg_grad, grad
            )

        agg_grad = tree_map(lambda x: x / n_steps, agg_grad)
        opt.update(model, agg_grad)
        mx.eval(model.parameters(), opt.state)
        train_sec = round(time.perf_counter() - t0, 2)
        wall_total = round(time.perf_counter() - wall_t0, 2)
        report["train_sec"]  = train_sec
        report["wall_total"] = wall_total
        report["per_step"]   = per_step

        # Aggregate stats across the micro-batches composing this one step.
        raw_values      = [s["raw_loss"]      for s in per_step]
        weighted_values = [s["weighted_loss"] for s in per_step]
        weight_values   = [s["sample_weight"] for s in per_step]

        raw_loss       = sum(raw_values)      / n_steps
        weighted_loss  = sum(weighted_values) / n_steps
        weights_mean   = sum(weight_values)   / n_steps
        weights_min    = min(weight_values)
        weights_max    = max(weight_values)

        all_finite = all(
            math.isfinite(v) for v in raw_values + weighted_values + weight_values
        )
        report["loss_finite"]   = all_finite
        report["raw_loss"]      = round(raw_loss,      6)
        report["weighted_loss"] = round(weighted_loss, 6)
        report["weights_mean"]  = round(weights_mean,  6)
        report["weights_min"]   = round(weights_min,   6)
        report["weights_max"]   = round(weights_max,   6)

        step_line(
            f"one_step_done: train_sec={train_sec} "
            f"raw_loss={raw_loss:.4f} weighted_loss={weighted_loss:.4f} "
            f"weights[mean={weights_mean:.3f} min={weights_min:.3f} "
            f"max={weights_max:.3f}] all_finite={all_finite}"
        )
        if not all_finite:
            write_report({
                "error": (f"non-finite values in raw={raw_values} "
                          f"weighted={weighted_values} weights={weight_values}"),
                "failure_category": "non_finite_loss",
            })
            return 3
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "one_step_train_failure"})
        return 4

    # ---- stage 4b: save adapter (manual — replaces what mlx_lm trainer did) ----
    try:
        report["stage_reached"] = "save_adapter"
        # Collect trainable parameters, flatten their tree, save as safetensors.
        from mlx.utils import tree_flatten
        trainable = dict(tree_flatten(model.trainable_parameters()))
        if not trainable:
            raise RuntimeError("no trainable parameters — nothing to save")
        mx.save_safetensors(str(adapter_file), trainable)
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "save_adapter_failure"})
        return 4

    # ---- stage 5: verify adapter file ----
    try:
        report["stage_reached"] = "checkpoint_check"
        if not adapter_file.exists():
            raise RuntimeError(f"adapter file not written: {adapter_file}")
        adapter_bytes = adapter_file.stat().st_size
        report["adapter_path"]  = str(adapter_file)
        report["adapter_bytes"] = int(adapter_bytes)
        step_line(f"adapter: {adapter_file} bytes={adapter_bytes}")
        if adapter_bytes <= 0:
            write_report({"error": "adapter is 0B",
                          "failure_category": "checkpoint_zero_bytes"})
            return 5
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "checkpoint_check_failure"})
        return 5

    # ---- stage 6: reload adapter (round-trip) ----
    try:
        report["stage_reached"] = "reload_adapter"
        from mlx_lm import load as mlx_load
        t0 = time.perf_counter()
        # mlx_lm.load expects an adapter DIRECTORY (containing the safetensors
        # + an adapter_config.json). Verify what the trainer wrote.
        adapter_dir = SCRATCH_DIR
        cfg_file = adapter_dir / "adapter_config.json"
        report["adapter_dir_listing"] = sorted(p.name for p in adapter_dir.iterdir())
        # Some MLX-LM versions only persist adapter_config when launched via the
        # CLI. If missing here, write the minimum required so reload works.
        if not cfg_file.exists():
            min_cfg = {
                "fine_tune_type":   "lora",
                "num_layers":       len(model.layers),
                "lora_parameters":  {"rank": recipe.lora.rank,
                                      "scale": float(recipe.lora.alpha),
                                      "dropout": recipe.lora.dropout,
                                      "keys": list(recipe.lora.target_modules)},
            }
            cfg_file.write_text(json.dumps(min_cfg, indent=2), encoding="utf-8")
            report["adapter_config_synth_written"] = True
        reloaded_model, reloaded_tok = mlx_load(
            recipe.base_model_path, adapter_path=str(adapter_dir)
        )
        reload_sec = round(time.perf_counter() - t0, 2)
        report["reload_sec"] = reload_sec
        step_line(f"adapter reloaded: reload_sec={reload_sec}")
    except Exception as e:
        write_report({"error": repr(e), "trace": traceback.format_exc(),
                      "failure_category": "reload_failure"})
        return 6

    # ---- success ----
    signal.alarm(0)
    report["verdict"] = "PASS"
    report["stage_reached"] = "complete"
    write_report()
    step_line(
        f"verdict=PASS adapter_bytes={report.get('adapter_bytes')} "
        f"raw_loss={report.get('raw_loss')} "
        f"weighted_loss={report.get('weighted_loss')} "
        f"weights[mean={report.get('weights_mean')} "
        f"min={report.get('weights_min')} max={report.get('weights_max')}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

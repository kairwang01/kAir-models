"""Round-1 MLX safe gate — end-to-end acceptance gate on the MLX path.

Chains the Round-1 preconditions that must hold before ACTUAL training starts:

    check 1. seq_len preflight — does every recipe source retain rows at the
             recipe's max_seq_len? (retained_rate must be > 0; FAIL if any
             source drops 100% of its rows).
    check 2. base model + LoRA load — mlx_lm.load + linear_to_lora_layers
             succeed, trainable_params > 0.
    check 3. dataset coverage — at least one weight-enabled AND one weight-
             disabled sample can be built from real manifests under the
             recipe's prompt_contract.
    check 4. weighted 1-step dry-run — value_and_grad + AdamW update runs,
             raw loss + weighted loss both finite, sample weights mean/min/
             max reported.
    check 5. checkpoint non-0B — adapter.safetensors is written with > 0 bytes.
    check 6. reload — mlx_lm.load(adapter_path=...) succeeds on the saved
             adapter (round-trip).

Checks 2-6 are covered by scripts/round_01_mlx_dry_run.py already; this gate
drives preflight + dry_run as subprocesses and aggregates both reports into a
single decision. Subprocess isolation matters: if the dry run OOMs Metal or
the MTL compiler dies, the gate process still exits cleanly with a parseable
report.

Report:
    artifacts/reports/training/round_01_mlx_safe_gate_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPORT_PATH   = Path("artifacts/reports/training/round_01_mlx_safe_gate_report.json")
PREFLIGHT_REPORT = Path("artifacts/reports/training/round_01_seq_len_preflight_report.json")
DRY_RUN_REPORT   = Path("artifacts/reports/training/round_01_mlx_dry_run_report.json")
PREFLIGHT_SCRIPT = Path("scripts/round_01_seq_len_preflight.py")
DRY_RUN_SCRIPT   = Path("scripts/round_01_mlx_dry_run.py")


FAIL_CATEGORIES = (
    "preflight_zero_retained",
    "preflight_script_failure",
    "load_or_lora_failure",
    "dataset_failure",
    "one_step_train_failure",
    "non_finite_loss",
    "checkpoint_zero_bytes",
    "reload_failure",
    "dry_run_script_failure",
    "import_dependency_failure",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def gate_line(msg: str) -> None:
    print(f"[safe-gate] {msg}", flush=True)


def _run_subprocess(argv: list[str], timeout_sec: int) -> dict[str, Any]:
    """Stream subprocess stdout live, return {returncode, elapsed_sec, timed_out}."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        # Line-buffered live tail.
        for line in proc.stdout:
            print(f"    | {line.rstrip()}", flush=True)
        rc = proc.wait(timeout=timeout_sec)
        return {"returncode": rc,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "timed_out": False}
    except subprocess.TimeoutExpired:
        proc.kill()
        return {"returncode": -1,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "timed_out": True}


def _load_json(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe",
                    default="configs/training/round_01_mps_safe_recipe.yaml")
    ap.add_argument("--preflight-timeout-sec", type=int, default=600)
    ap.add_argument("--dry-run-timeout-sec",   type=int, default=1200)
    args = ap.parse_args(argv)

    started_at = _now_iso()
    gate_line(f"started_at_utc={started_at}")
    gate_line(f"recipe={args.recipe}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    failure_category: str | None = None

    report: dict[str, Any] = {
        "schema":           "kAir_models.training.mlx_safe_gate_report/v1",
        "started_at_utc":   started_at,
        "recipe":           args.recipe,
        "verdict":          "FAIL",
        "failure_category": None,
        "failure_category_vocab": list(FAIL_CATEGORIES),
        "checks":           checks,
    }

    def write_and_return(rc: int) -> int:
        report["finished_at_utc"] = _now_iso()
        report["failure_category"] = failure_category
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        passed = sum(1 for c in checks if c["passed"])
        gate_line(
            f"verdict={report['verdict']} "
            f"failure_category={failure_category} "
            f"checks_passed={passed}/{len(checks)} -> {REPORT_PATH}"
        )
        return rc

    # ---- check 1: preflight ----
    gate_line("check 1/6: seq_len preflight")
    if not PREFLIGHT_SCRIPT.exists():
        failure_category = "preflight_script_failure"
        checks.append({"id": "preflight", "passed": False,
                       "error": f"missing: {PREFLIGHT_SCRIPT}"})
        return write_and_return(2)

    pf_rc = _run_subprocess(
        [sys.executable, "-u", str(PREFLIGHT_SCRIPT),
         "--recipe", args.recipe],
        timeout_sec=args.preflight_timeout_sec,
    )
    pf_data = _load_json(PREFLIGHT_REPORT)
    if pf_data is None:
        failure_category = "preflight_script_failure"
        checks.append({
            "id": "preflight", "passed": False,
            "returncode": pf_rc["returncode"],
            "elapsed_sec": pf_rc["elapsed_sec"],
            "timed_out": pf_rc["timed_out"],
            "error": f"preflight report missing: {PREFLIGHT_REPORT}",
        })
        return write_and_return(2)

    preflight_pass = (
        pf_rc["returncode"] == 0
        and pf_data.get("verdict") == "PASS"
        and (pf_data.get("overall") or {}).get("retained_rate", 0) > 0
    )
    checks.append({
        "id":             "preflight",
        "passed":         preflight_pass,
        "returncode":     pf_rc["returncode"],
        "elapsed_sec":    pf_rc["elapsed_sec"],
        "timed_out":      pf_rc["timed_out"],
        "verdict":        pf_data.get("verdict"),
        "retained_rate":  (pf_data.get("overall") or {}).get("retained_rate"),
        "seen":           (pf_data.get("overall") or {}).get("seen"),
        "retained":       (pf_data.get("overall") or {}).get("retained"),
        "dropped_prompt": (pf_data.get("overall") or {}).get("dropped_prompt_too_long"),
        "prompt_p95":     ((pf_data.get("overall") or {})
                           .get("prompt_len_stats") or {}).get("p95"),
        "full_p95":       ((pf_data.get("overall") or {})
                           .get("full_len_stats") or {}).get("p95"),
        "recipe_max_seq_len": pf_data.get("recipe_max_seq_len"),
        "report_path":    str(PREFLIGHT_REPORT),
    })
    if not preflight_pass:
        rate = (pf_data.get("overall") or {}).get("retained_rate", 0)
        failure_category = ("preflight_zero_retained" if rate == 0
                            else "preflight_script_failure")
        return write_and_return(2)
    gate_line(f"check 1/6: PASS "
              f"retained_rate={(pf_data.get('overall') or {}).get('retained_rate')} "
              f"seen={(pf_data.get('overall') or {}).get('seen')}")

    # ---- check 2-6: dry run (covers load + dataset + 1-step weighted + ckpt + reload) ----
    gate_line("checks 2-6/6: mlx dry run (load + dataset + weighted 1-step + "
              "checkpoint + reload)")
    if not DRY_RUN_SCRIPT.exists():
        failure_category = "dry_run_script_failure"
        checks.append({"id": "dry_run", "passed": False,
                       "error": f"missing: {DRY_RUN_SCRIPT}"})
        return write_and_return(2)

    dr_rc = _run_subprocess(
        [sys.executable, "-u", str(DRY_RUN_SCRIPT),
         "--recipe", args.recipe,
         "--hard-timeout-sec", str(args.dry_run_timeout_sec)],
        timeout_sec=args.dry_run_timeout_sec + 60,
    )
    dr_data = _load_json(DRY_RUN_REPORT)
    if dr_data is None:
        failure_category = "dry_run_script_failure"
        checks.append({
            "id":          "dry_run",
            "passed":      False,
            "returncode":  dr_rc["returncode"],
            "elapsed_sec": dr_rc["elapsed_sec"],
            "timed_out":   dr_rc["timed_out"],
            "error":       f"dry run report missing: {DRY_RUN_REPORT}",
        })
        return write_and_return(2)

    # Decompose the dry run report into the 5 individual gate checks so the
    # user can see exactly which sub-step failed if the whole thing fell over.
    dr_verdict = dr_data.get("verdict")
    dr_stage   = dr_data.get("stage_reached")

    # check 2: load + LoRA
    load_pass = dr_stage not in (None, "imports")
    checks.append({
        "id":               "load_and_lora",
        "passed":           load_pass,
        "stage_reached":    dr_stage,
        "load_sec":         dr_data.get("load_sec"),
        "trainable_params": dr_data.get("trainable_params"),
        "total_params":     dr_data.get("total_params"),
        "trainable_pct":    dr_data.get("trainable_pct"),
    })
    if not load_pass:
        failure_category = dr_data.get("failure_category") or "load_or_lora_failure"
        return write_and_return(2)

    # check 3: dataset coverage (>= 2 weighted samples built, spanning both
    # weight-enabled and weight-disabled sources)
    samples = dr_data.get("samples") or []
    have_weighted_sample  = any(abs(float(s.get("weight") or 1.0) - 1.0) > 1e-9
                                for s in samples)
    have_passthrough      = any(abs(float(s.get("weight") or 1.0) - 1.0) <= 1e-9
                                for s in samples)
    dataset_pass = (len(samples) >= 2 and have_weighted_sample and have_passthrough)
    checks.append({
        "id":                    "dataset_coverage",
        "passed":                dataset_pass,
        "samples":               samples,
        "has_weighted_sample":   have_weighted_sample,
        "has_passthrough":       have_passthrough,
    })
    if not dataset_pass:
        failure_category = "dataset_failure"
        return write_and_return(2)

    # check 4: weighted one-step dry-run (loss finite, weight stats present)
    loss_finite = bool(dr_data.get("loss_finite"))
    weighted_keys_present = all(
        k in dr_data for k in ("raw_loss", "weighted_loss",
                                "weights_mean", "weights_min", "weights_max")
    )
    weighted_values_distinct = (
        dr_data.get("weights_min") is not None
        and dr_data.get("weights_max") is not None
        and dr_data["weights_min"] != dr_data["weights_max"]
    )
    step_pass = loss_finite and weighted_keys_present and weighted_values_distinct
    checks.append({
        "id":                      "weighted_one_step",
        "passed":                  step_pass,
        "train_sec":               dr_data.get("train_sec"),
        "raw_loss":                dr_data.get("raw_loss"),
        "weighted_loss":           dr_data.get("weighted_loss"),
        "weights_mean":            dr_data.get("weights_mean"),
        "weights_min":             dr_data.get("weights_min"),
        "weights_max":             dr_data.get("weights_max"),
        "loss_finite":             loss_finite,
        "weighted_keys_present":   weighted_keys_present,
        "weighted_values_distinct": weighted_values_distinct,
    })
    if not step_pass:
        failure_category = ("non_finite_loss" if not loss_finite
                            else "one_step_train_failure")
        return write_and_return(2)

    # check 5: checkpoint non-0B
    adapter_bytes = dr_data.get("adapter_bytes") or 0
    ckpt_pass = adapter_bytes > 0
    checks.append({
        "id":            "checkpoint_non_zero",
        "passed":        ckpt_pass,
        "adapter_path":  dr_data.get("adapter_path"),
        "adapter_bytes": adapter_bytes,
    })
    if not ckpt_pass:
        failure_category = "checkpoint_zero_bytes"
        return write_and_return(2)

    # check 6: reload round-trip
    reload_sec = dr_data.get("reload_sec")
    reload_pass = (dr_verdict == "PASS" and dr_stage == "complete"
                   and reload_sec is not None)
    checks.append({
        "id":          "adapter_reload",
        "passed":      reload_pass,
        "reload_sec":  reload_sec,
        "dry_run_verdict": dr_verdict,
        "dry_run_stage":   dr_stage,
    })
    if not reload_pass:
        failure_category = "reload_failure"
        return write_and_return(2)

    # ---- success ----
    report["verdict"] = "PASS"
    gate_line(
        f"checks 2-6/6: PASS "
        f"load_sec={dr_data.get('load_sec')} "
        f"train_sec={dr_data.get('train_sec')} "
        f"raw={dr_data.get('raw_loss')} "
        f"weighted={dr_data.get('weighted_loss')} "
        f"weights[mean={dr_data.get('weights_mean')} "
        f"min={dr_data.get('weights_min')} max={dr_data.get('weights_max')}] "
        f"adapter_bytes={adapter_bytes} reload_sec={reload_sec}"
    )
    return write_and_return(0)


if __name__ == "__main__":
    raise SystemExit(main())

"""score_baseline — score combined-record base prediction dumps and emit:

  - base_metrics_raw.json          per-source + combined router/calibration metrics
  - base_gate_report.json          PASS/FAIL verdict against configs/eval/offline_gate.yaml
  - base_top50_failures.json       worst-50 failures across the three sources for analysis

Reads the JSONL files written by base_baseline_predict (each record carries `truth`
+ `prediction` inline), so we don't need separate truth files.

This is the pre-train baseline measurement. Numbers will be lower than for a fine-tuned
model — that's the point. The PASS/FAIL verdict is honest: base will FAIL the offline_gate
thresholds (those are tuned for fine-tuned outputs) and that becomes the lift target for
Round 1.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from kair_models.contracts import (
    CROSS_TOOL_REASON_CODES,
    REASON_CODES_BY_TOOL,
    TOOL_IDS,
)


def _load_combined(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _f1(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def _is_valid_label(pred: dict | None) -> bool:
    """Lightweight schema check on the canonical-adapter output."""
    if not isinstance(pred, dict):
        return False
    if pred.get("tool") not in TOOL_IDS:
        return False
    rc = pred.get("reason_code")
    legal = set(CROSS_TOOL_REASON_CODES) | set(REASON_CODES_BY_TOOL.get(pred["tool"], ()))
    if rc not in legal:
        return False
    if not isinstance(pred.get("needs_clarification"), bool):
        return False
    conf = pred.get("confidence")
    if not (isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0):
        return False
    return True


def _router_metrics(records: list[dict]) -> dict:
    n = len(records)
    valid = correct_tool = arg_em = 0
    tp = defaultdict(int); fp = defaultdict(int); fn_ = defaultdict(int)
    clar_tp = clar_fp = clar_fn = clar_tn = 0
    schema_locked_count = 0
    latencies: list[int] = []

    for rec in records:
        pred = rec.get("prediction")
        truth = rec["truth"]
        is_valid = _is_valid_label(pred) if pred is not None else False
        if is_valid: valid += 1
        if rec.get("schema_locked"): schema_locked_count += 1

        t_tool = truth["tool"]
        p_tool = pred.get("tool") if is_valid else None

        if p_tool == t_tool:
            correct_tool += 1
            tp[t_tool] += 1
            if pred.get("args") == truth.get("args"):
                arg_em += 1
        else:
            fn_[t_tool] += 1
            if p_tool is not None:
                fp[p_tool] += 1

        t_clar = bool(truth.get("needs_clarification"))
        p_clar = bool(pred.get("needs_clarification")) if is_valid else False
        if   t_clar and p_clar:     clar_tp += 1
        elif t_clar and not p_clar: clar_fn += 1
        elif not t_clar and p_clar: clar_fp += 1
        else:                       clar_tn += 1

        if rec.get("latency_ms"): latencies.append(int(rec["latency_ms"]))

    per_tool_f1 = {}
    for t in TOOL_IDS:
        p = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) else 0.0
        r = tp[t] / (tp[t] + fn_[t]) if (tp[t] + fn_[t]) else 0.0
        per_tool_f1[t] = {"precision": round(p, 4), "recall": round(r, 4),
                          "f1": round(_f1(p, r), 4)}
    macro_f1 = round(sum(v["f1"] for v in per_tool_f1.values()) / len(TOOL_IDS), 4)
    observed = [t for t in TOOL_IDS if (tp[t] + fn_[t]) > 0]
    obs_macro = round(
        sum(per_tool_f1[t]["f1"] for t in observed) / max(1, len(observed)), 4)

    clar_p = clar_tp / (clar_tp + clar_fp) if (clar_tp + clar_fp) else 0.0
    clar_r = clar_tp / (clar_tp + clar_fn) if (clar_tp + clar_fn) else 0.0

    out = {
        "n_paired":         n,
        "schema_locked_pct": round(100.0 * schema_locked_count / n, 2) if n else 0.0,
        "json_validity":    round(valid / n, 4) if n else 0.0,
        "tool_accuracy":    round(correct_tool / n, 4) if n else 0.0,
        "argument_exact_match": round(arg_em / n, 4) if n else 0.0,
        "per_tool_f1":      per_tool_f1,
        "per_tool_macro_f1": macro_f1,
        "observed_tools":   observed,
        "observed_tool_count": len(observed),
        "observed_tool_macro_f1": obs_macro,
        "clarification_precision": round(clar_p, 4),
        "clarification_recall":    round(clar_r, 4),
        "clarification_f1":        round(_f1(clar_p, clar_r), 4),
        "clarification_confusion": {"tp": clar_tp, "fp": clar_fp,
                                    "fn": clar_fn, "tn": clar_tn},
    }
    if latencies:
        latencies.sort()
        out["latency_ms"] = {
            "p50": latencies[len(latencies) // 2],
            "p95": latencies[int(len(latencies) * 0.95)],
            "max": latencies[-1],
        }
    return out


def _calibration(records: list[dict], bins: int = 10) -> dict:
    bin_count = [0] * bins
    bin_correct = [0] * bins
    bin_conf_sum = [0.0] * bins
    n = 0

    def _bin_idx(c: float) -> int:
        if c >= 1.0: return bins - 1
        if c <= 0.0: return 0
        return min(int(c * bins), bins - 1)

    for rec in records:
        pred = rec.get("prediction")
        if not isinstance(pred, dict): continue
        c = pred.get("confidence")
        if not isinstance(c, (int, float)): continue
        n += 1
        b = _bin_idx(float(c))
        bin_count[b] += 1
        bin_conf_sum[b] += float(c)
        truth = rec["truth"]
        if (pred.get("tool") == truth.get("tool") and
                bool(pred.get("needs_clarification")) == bool(truth.get("needs_clarification"))):
            bin_correct[b] += 1

    ece = 0.0
    per_bin = []
    for b in range(bins):
        if bin_count[b] == 0:
            per_bin.append({"bin": b, "n": 0, "avg_conf": None, "accuracy": None})
            continue
        avg_c = bin_conf_sum[b] / bin_count[b]
        acc   = bin_correct[b] / bin_count[b]
        per_bin.append({"bin": b, "n": bin_count[b],
                        "avg_conf": round(avg_c, 4), "accuracy": round(acc, 4)})
        if n: ece += (bin_count[b] / n) * abs(avg_c - acc)
    return {"n_scored": n, "bins": bins, "ece": round(ece, 4), "per_bin": per_bin}


# ---- top-50 failures ---------------------------------------------------------

def _failure_severity(rec: dict) -> tuple[int, int]:
    """Lower is worse (sorts first). Returns (severity_class, secondary)."""
    pred = rec.get("prediction")
    truth = rec["truth"]
    if pred is None:
        return (0, len(rec.get("violations", [])))   # parse / hard-violation: worst
    if pred.get("tool") != truth.get("tool"):
        return (1, len(rec.get("violations", [])))
    if pred.get("args") != truth.get("args"):
        return (2, len(rec.get("violations", [])))
    if bool(pred.get("needs_clarification")) != bool(truth.get("needs_clarification")):
        return (3, len(rec.get("violations", [])))
    return (9, 0)  # not a failure


def _top_failures(all_records: list[tuple[str, dict]], k: int = 50) -> list[dict]:
    """all_records: list of (source_name, record). Returns the k worst failures."""
    failures = []
    for src, rec in all_records:
        sev = _failure_severity(rec)
        if sev[0] == 9:
            continue
        failures.append((sev, src, rec))
    failures.sort(key=lambda x: x[0])
    out = []
    for sev, src, rec in failures[:k]:
        truth = rec["truth"]
        pred = rec.get("prediction")
        out.append({
            "source":     src,
            "id":         rec.get("sample_id") or rec.get("id"),
            "utterance":  rec.get("utterance", ""),
            "severity_class": ("hard_violation", "tool_mismatch",
                                "args_mismatch", "clarify_mismatch")[sev[0]],
            "truth": {
                "tool":  truth["tool"],
                "args":  truth["args"],
                "needs_clarification": truth["needs_clarification"],
                "reason_code": truth.get("reason_code"),
            },
            "prediction":         pred,
            "violations":         rec.get("violations", []),
            "raw_text_excerpt":   (rec.get("raw_text", "") or "")[:240],
        })
    return out


# ---- gate evaluation ---------------------------------------------------------

def _load_gate_config(path: Path) -> dict:
    import yaml  # type: ignore
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _evaluate_gates(metrics: dict, calibration: dict, gate_cfg: dict) -> dict:
    gate_results = []
    all_pass = True
    for g in gate_cfg["gates"]:
        metric = g["metric"]
        src = g.get("from", "router")
        if src == "router":
            value = metrics.get(metric)
        elif src == "calibration":
            value = calibration.get(metric)
        else:
            value = None
        passed = True
        reason = "ok"
        if value is None:
            passed = False; reason = "metric not present"
        else:
            if "min" in g and value < g["min"]:
                passed = False; reason = f"value {value} < min {g['min']}"
            if "max" in g and value > g["max"]:
                passed = False; reason = f"value {value} > max {g['max']}"
        gate_results.append({
            "metric": metric, "from": src, "value": value,
            "min": g.get("min"), "max": g.get("max"),
            "passed": passed, "reason": reason,
        })
        all_pass = all_pass and passed
    return {"all_pass": all_pass, "verdict": "PASS" if all_pass else "FAIL",
            "gates": gate_results}


# ---- main --------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="artifacts/reports/base")
    ap.add_argument("--gate-config", default="configs/eval/offline_gate.yaml")
    ap.add_argument("--top-k", type=int, default=50)
    args = ap.parse_args(argv)

    d = Path(args.in_dir)
    sources = {
        "dev":     d / "base_dev_predictions.jsonl",
        "test":    d / "base_test_predictions.jsonl",
        "runtime": d / "base_runtime_replay_predictions.jsonl",
    }

    per_source_metrics: dict[str, dict] = {}
    per_source_calib: dict[str, dict] = {}
    all_records: list[tuple[str, dict]] = []
    combined_records: list[dict] = []

    for name, path in sources.items():
        if not path.exists():
            per_source_metrics[name] = {"missing": True}
            per_source_calib[name]   = {"missing": True}
            continue
        records = _load_combined(path)
        per_source_metrics[name] = _router_metrics(records)
        per_source_calib[name]   = _calibration(records)
        all_records.extend((name, r) for r in records)
        combined_records.extend(records)

    combined_metrics  = _router_metrics(combined_records) if combined_records else {}
    combined_calib    = _calibration(combined_records) if combined_records else {}

    metrics_doc = {
        "model": "Qwen3.5-0.8B (BASE, no fine-tune)",
        "generated_by": "base_baseline_predict + score_baseline",
        "per_source": {n: {"router": per_source_metrics[n],
                           "calibration": per_source_calib[n]} for n in sources},
        "combined": {"router": combined_metrics, "calibration": combined_calib},
        "n_records_combined": len(combined_records),
    }

    gate_cfg = _load_gate_config(Path(args.gate_config))
    gate_doc = _evaluate_gates(combined_metrics, combined_calib, gate_cfg)
    gate_doc["config"]   = args.gate_config
    gate_doc["scope"]    = "combined dev + test + runtime_replay"
    gate_doc["model"]    = "Qwen3.5-0.8B BASE (pre-fine-tune baseline)"
    gate_doc["mock"]     = False
    gate_doc["base_schema_lock_pass"] = (
        combined_metrics.get("schema_locked_pct", 0.0) == 100.0
    )

    failures_doc = _top_failures(all_records, k=args.top_k)

    (d / "base_metrics_raw.json").write_text(
        json.dumps(metrics_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "base_gate_report.json").write_text(
        json.dumps(gate_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "base_top50_failures.json").write_text(
        json.dumps(failures_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "verdict": gate_doc["verdict"],
        "schema_locked_pct_combined": combined_metrics.get("schema_locked_pct"),
        "tool_accuracy_combined":     combined_metrics.get("tool_accuracy"),
        "json_validity_combined":     combined_metrics.get("json_validity"),
        "ece_combined":               combined_calib.get("ece"),
        "n_records_combined":         len(combined_records),
        "n_failures_in_top_k":        len(failures_doc),
    }, ensure_ascii=False, indent=2))
    return 0 if gate_doc["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Compute router metrics: tool accuracy, per-tool macro F1, clarification P/R, JSON validity.

Inputs:
  --predictions  JSONL with per-sample model output: {id, prediction: {<label-shape>}, raw_text?, latency_ms?}
  --truth        JSONL with ground-truth samples (RouterTrainingSample shape)

Output:
  --report       JSON file with metrics block.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path

from kair_models.contracts import TOOL_IDS, ROUTER_SAMPLE_SCHEMA, REASON_CODES_BY_TOOL, CROSS_TOOL_REASON_CODES


def _load_jsonl(p: Path) -> dict[str, dict]:
    out = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                out[obj["id"]] = obj
    return out


def _validate_prediction_json(pred: dict) -> bool:
    """Strict structural check + reason_code vocabulary check."""
    import jsonschema
    schema = json.loads(ROUTER_SAMPLE_SCHEMA.read_text())
    label_schema = schema["properties"]["label"]
    try:
        jsonschema.Draft202012Validator(label_schema).validate(pred)
    except jsonschema.ValidationError:
        return False
    tool = pred.get("tool")
    rc = pred.get("reason_code")
    if tool not in REASON_CODES_BY_TOOL: return False
    allowed = set(REASON_CODES_BY_TOOL[tool]) | set(CROSS_TOOL_REASON_CODES)
    return rc in allowed


def _f1(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--truth",       type=Path, required=True)
    ap.add_argument("--report",      type=Path, required=True)
    args = ap.parse_args(argv)

    preds = _load_jsonl(args.predictions)
    truths = _load_jsonl(args.truth)

    paired = [(truths[i], preds[i]) for i in truths if i in preds]
    n = len(paired)

    valid = 0
    correct_tool = 0
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int)
    clar_tp = clar_fp = clar_fn = clar_tn = 0
    arg_em = 0
    latencies = []

    for truth, pred_row in paired:
        pred = pred_row.get("prediction", {})
        is_valid = _validate_prediction_json(pred)
        if is_valid: valid += 1

        t_label = truth["label"]
        p_tool = pred.get("tool") if is_valid else None
        t_tool = t_label["tool"]

        if p_tool == t_tool:
            correct_tool += 1
            tp[t_tool] += 1
        else:
            fn[t_tool] += 1
            if p_tool is not None:
                fp[p_tool] += 1

        # arg exact-match (only if tool matched)
        if p_tool == t_tool and pred.get("args") == t_label.get("args"):
            arg_em += 1

        # clarification metrics
        t_clar = bool(t_label.get("needs_clarification"))
        p_clar = bool(pred.get("needs_clarification")) if is_valid else False
        if t_clar and p_clar:     clar_tp += 1
        elif t_clar and not p_clar: clar_fn += 1
        elif not t_clar and p_clar: clar_fp += 1
        else:                      clar_tn += 1

        if "latency_ms" in pred_row: latencies.append(pred_row["latency_ms"])

    per_tool_f1 = {}
    for t in TOOL_IDS:
        p = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) else 0.0
        r = tp[t] / (tp[t] + fn[t]) if (tp[t] + fn[t]) else 0.0
        per_tool_f1[t] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(_f1(p, r), 4)}
    macro_f1 = round(sum(v["f1"] for v in per_tool_f1.values()) / max(1, len(TOOL_IDS)), 4)
    observed_tools = [t for t in TOOL_IDS if (tp[t] + fn[t]) > 0]
    observed_macro_f1 = round(
        sum(per_tool_f1[t]["f1"] for t in observed_tools) / max(1, len(observed_tools)),
        4,
    )

    clar_p = clar_tp / (clar_tp + clar_fp) if (clar_tp + clar_fp) else 0.0
    clar_r = clar_tp / (clar_tp + clar_fn) if (clar_tp + clar_fn) else 0.0

    report = {
        "n_paired": n,
        "json_validity": round(valid / n, 4) if n else 1.0,
        "tool_accuracy": round(correct_tool / n, 4) if n else 0.0,
        "argument_exact_match": round(arg_em / n, 4) if n else 0.0,
        "per_tool_f1": per_tool_f1,
        "per_tool_macro_f1": macro_f1,
        "observed_tools": observed_tools,
        "observed_tool_count": len(observed_tools),
        "observed_tool_macro_f1": observed_macro_f1,
        "clarification_precision": round(clar_p, 4),
        "clarification_recall":    round(clar_r, 4),
        "clarification_f1":        round(_f1(clar_p, clar_r), 4),
        "clarification_confusion": {"tp": clar_tp, "fp": clar_fp, "fn": clar_fn, "tn": clar_tn},
    }
    if latencies:
        latencies.sort()
        report["latency_ms"] = {
            "p50": latencies[len(latencies) // 2],
            "p95": latencies[int(len(latencies) * 0.95)],
            "max": latencies[-1],
        }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

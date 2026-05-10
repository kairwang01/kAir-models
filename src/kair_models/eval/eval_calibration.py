"""Compute Expected Calibration Error (ECE) over the predictions file.

A prediction is "correct" when predicted_tool == truth_tool AND
predicted_needs_clarification == truth_needs_clarification.

We use 10 equally-spaced confidence bins by default.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _load(p: Path) -> dict[str, dict]:
    out = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                out[obj["id"]] = obj
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--truth",       type=Path, required=True)
    ap.add_argument("--report",      type=Path, required=True)
    ap.add_argument("--bins",        type=int, default=10)
    args = ap.parse_args(argv)

    preds = _load(args.predictions)
    truths = _load(args.truth)
    paired = [(truths[i], preds[i]) for i in truths if i in preds]

    bin_count = [0] * args.bins
    bin_correct = [0] * args.bins
    bin_conf_sum = [0.0] * args.bins
    n = 0

    def _bin_index(c: float) -> int:
        if c >= 1.0: return args.bins - 1
        if c <= 0.0: return 0
        return min(int(c * args.bins), args.bins - 1)

    for truth, p_row in paired:
        pred = p_row.get("prediction", {})
        conf = pred.get("confidence")
        if not isinstance(conf, (int, float)):
            continue
        n += 1
        b = _bin_index(float(conf))
        bin_count[b] += 1
        bin_conf_sum[b] += float(conf)
        t_label = truth["label"]
        correct = (
            pred.get("tool") == t_label.get("tool")
            and bool(pred.get("needs_clarification")) == bool(t_label.get("needs_clarification"))
        )
        if correct:
            bin_correct[b] += 1

    ece = 0.0
    bins_report = []
    for b in range(args.bins):
        if bin_count[b] == 0:
            bins_report.append({"bin": b, "n": 0, "avg_conf": None, "accuracy": None})
            continue
        avg_conf = bin_conf_sum[b] / bin_count[b]
        acc = bin_correct[b] / bin_count[b]
        bins_report.append({"bin": b, "n": bin_count[b],
                            "avg_conf": round(avg_conf, 4), "accuracy": round(acc, 4)})
        ece += (bin_count[b] / n) * abs(avg_conf - acc) if n else 0.0

    report = {
        "n_scored":     n,
        "bins":         args.bins,
        "ece":          round(ece, 4),
        "per_bin":      bins_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

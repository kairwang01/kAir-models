"""Compute replay metrics: Hit@1 accept, Hit@1 completed, not_aligned delta.

Replay row format:
  {
    "id": "...",
    "predicted_tool": "music.search_play",
    "candidates_top_k": ["music.search_play", "answer.direct"],
    "user_signal": "accept" | "completion" | "dismiss" | "not_aligned" | "ignore",
    "production_tool": "music.search_play"     # what prod did at the time, optional
  }

Hit@1 accept     = fraction of accept rows where predicted_tool == production_tool (or accepted match)
Hit@1 completed  = same restricted to completion rows
not_aligned_rate = fraction of all signalled rows where signal == not_aligned
not_aligned_delta = report's rate minus baseline (passed via --baseline-not-aligned-rate)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _load_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--baseline-not-aligned-rate", type=float, default=None,
                    help="Round_N-1 not_aligned rate; report computes the delta.")
    args = ap.parse_args(argv)

    accept_total = accept_hit = 0
    completion_total = completion_hit = 0
    signalled = 0
    not_aligned = 0

    for row in _load_jsonl(args.replay):
        sig = row.get("user_signal")
        if sig is None or sig == "ignore":
            continue
        signalled += 1
        if sig == "not_aligned":
            not_aligned += 1
        target = row.get("production_tool") or row.get("predicted_tool")
        pred = row.get("predicted_tool")
        if sig == "accept":
            accept_total += 1
            if pred == target:
                accept_hit += 1
        elif sig == "completion":
            completion_total += 1
            if pred == target:
                completion_hit += 1

    rate = (not_aligned / signalled) if signalled else 0.0
    report = {
        "signalled_rows": signalled,
        "accept_total":     accept_total,
        "accepted_path_hit_at_1":  round(accept_hit / accept_total, 4) if accept_total else None,
        "completion_total": completion_total,
        "completed_path_hit_at_1": round(completion_hit / completion_total, 4) if completion_total else None,
        "not_aligned_rate": round(rate, 4),
        "not_aligned_delta": round(rate - args.baseline_not_aligned_rate, 4) if args.baseline_not_aligned_rate is not None else None,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

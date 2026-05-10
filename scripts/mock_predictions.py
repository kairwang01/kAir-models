#!/usr/bin/env python3
"""Generate mock router predictions from a truth file.

The smoke chain needs predictions to validate the eval/gate pipeline end-to-end
even when the actual model (mlx-lm + llama.cpp) is not yet installed. This script
produces predictions that are mostly-correct with controllable noise, so we can
prove eval scripts and gates produce PASS/FAIL deterministically.

Each output row:
  {"id": ..., "prediction": <label-shape>, "raw_text": "...", "latency_ms": int}

Real predictions (from a trained router) MUST follow the same row shape.
"""
from __future__ import annotations
import argparse, copy, json, random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kair_models.contracts import TOOL_IDS, REASON_CODES_BY_TOOL, default_args


EXAMPLE_ARGS_BY_TOOL = {
    "music.search_play": {"query": "something upbeat"},
    "message.compose_send": {"message_body": "Quick update"},
    "route.plan_navigate": {"destination": "home"},
    "search.web": {"query": "latest update"},
    "answer.direct": {"response_text": "Here you go."},
}


def _plausible_args(tool_id: str) -> dict:
    args = default_args(tool_id)
    args.update(EXAMPLE_ARGS_BY_TOOL[tool_id])
    return args


def perturb(label: dict, rng: random.Random, noise: float) -> tuple[dict, bool]:
    out = copy.deepcopy(label)
    tool_wrong = False
    clarify_wrong = False

    if rng.random() < noise:
        # flip tool to a different one
        choices = [t for t in TOOL_IDS if t != out["tool"]]
        out["tool"] = rng.choice(choices)
        out["reason_code"] = rng.choice(list(REASON_CODES_BY_TOOL[out["tool"]]))
        out["args"] = _plausible_args(out["tool"])
        tool_wrong = True

    if rng.random() < noise * 0.4:
        out["needs_clarification"] = not out["needs_clarification"]
        if out["needs_clarification"] and not out.get("clarification_question"):
            out["clarification_question"] = "Could you tell me more?"
        if not out["needs_clarification"]:
            out["clarification_question"] = None
        clarify_wrong = True

    if not out["needs_clarification"]:
        out["clarification_question"] = None

    is_correct = (not tool_wrong) and (not clarify_wrong)
    if is_correct:
        base = float(label.get("confidence", 0.9))
        out["confidence"] = round(min(0.99, max(0.9, base + rng.uniform(-0.02, 0.06))), 2)
    elif tool_wrong:
        out["confidence"] = round(rng.uniform(0.03, 0.18), 2)
    else:
        out["confidence"] = round(rng.uniform(0.08, 0.25), 2)
    return out, is_correct


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth",   type=Path, required=True)
    ap.add_argument("--out",     type=Path, required=True)
    ap.add_argument("--noise",   type=float, default=0.10)
    ap.add_argument("--seed",    type=int,   default=0)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.truth.open(encoding="utf-8") as fin, args.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            pred, is_correct = perturb(obj["label"], rng, args.noise)
            fout.write(json.dumps({
                "id": obj["id"],
                "prediction": pred,
                "raw_text": json.dumps(pred, ensure_ascii=False),
                "latency_ms": rng.randint(40, 120),
                "source": "mock",
                "mock_correct": is_correct,
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} mock predictions (noise={args.noise}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

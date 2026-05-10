"""Combine 4 V1 datasets, deduplicate, split into train/dev/test, and emit a stats report.

CLI:
  python -m kair_models.datasets.pack_round_data \
      --easy data/raw/synthetic/synthetic_easy.jsonl \
      --mixed data/raw/synthetic/synthetic_mixed.jsonl \
      --hardcases data/raw/synthetic/hard_cases.jsonl \
      --balance data/raw/synthetic/tool_specific_balance.jsonl \
      --out-dir data/processed \
      --stats-out data/processed/dataset_stats.json \
      --train 0.8 --dev 0.1 --test 0.1 --seed 42
"""
from __future__ import annotations
import argparse, json, random, hashlib, re
from collections import Counter, defaultdict
from pathlib import Path

from kair_models.contracts import TOOL_IDS
from kair_models.datasets.runtime_exports import build_runtime_round0_rows

CN = re.compile(r"[\u4e00-\u9fff]")
EN = re.compile(r"[A-Za-z]")


def lang_class(s: str) -> str:
    has_cn = bool(CN.search(s))
    has_en = bool(EN.search(s))
    if has_cn and has_en: return "code_switch"
    if has_cn: return "zh"
    if has_en: return "en"
    return "other"


def _stats(samples: list[dict]) -> dict:
    n = len(samples)
    by_tool = Counter(s["label"]["tool"] for s in samples)
    by_lang = Counter(lang_class(s["utterance"]) for s in samples)
    clarify = sum(1 for s in samples if s["label"]["needs_clarification"])
    by_reason = Counter(s["label"]["reason_code"] for s in samples)
    by_object = Counter(
        s.get("runtime_bridge", {}).get("runtime_object_type") or "none"
        for s in samples
    )
    by_bridge_kind = Counter(
        s.get("runtime_bridge", {}).get("bridge_kind") or "none"
        for s in samples
    )
    by_terminal = Counter(
        s.get("runtime_bridge", {}).get("terminal_outcome") or "none"
        for s in samples
    )
    utt_keys = [s["utterance"].strip().lower() for s in samples]
    dup_count = n - len(set(utt_keys))
    return {
        "total": n,
        "tool_distribution": {t: by_tool.get(t, 0) for t in TOOL_IDS},
        "tool_distribution_pct": {t: round(by_tool.get(t, 0) / n * 100, 2) if n else 0 for t in TOOL_IDS},
        "language_distribution": dict(by_lang),
        "language_distribution_pct": {k: round(v / n * 100, 2) for k, v in by_lang.items()} if n else {},
        "clarification_count": clarify,
        "clarification_pct": round(clarify / n * 100, 2) if n else 0.0,
        "reason_code_top": dict(by_reason.most_common(10)),
        "object_type_distribution": dict(by_object),
        "bridge_kind_distribution": dict(by_bridge_kind),
        "terminal_outcome_distribution": dict(by_terminal),
        "duplicate_utterances": dup_count,
        "duplicate_pct": round(dup_count / n * 100, 2) if n else 0.0,
    }


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, samples: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def _dedupe(samples: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for s in samples:
        normalized = {
            "utterance": s["utterance"].strip().lower(),
            "language": s.get("language"),
            "tool_candidates": s.get("tool_candidates"),
            "context": s.get("context", {}),
            "label": {
                "tool": s["label"]["tool"],
                "args": s["label"].get("args"),
                "needs_clarification": s["label"].get("needs_clarification"),
                "clarification_question": s["label"].get("clarification_question"),
                "reason_code": s["label"].get("reason_code"),
            },
        }
        key = hashlib.sha256(
            json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _bucket_key(sample: dict) -> tuple[str, bool]:
    return sample["label"]["tool"], bool(sample["label"]["needs_clarification"])


def _pop_coverage_sample(
    groups: dict[tuple[str, bool], list[dict]],
    tool: str,
    prefer_clarification: bool,
) -> dict | None:
    preferred_key = (tool, True) if prefer_clarification else (tool, False)
    if groups.get(preferred_key):
        return groups[preferred_key].pop()
    fallback_key = (tool, False) if prefer_clarification else (tool, True)
    if groups.get(fallback_key):
        return groups[fallback_key].pop()
    return None


def _pop_matching_sample(
    groups: dict[tuple[str, bool], list[dict]],
    predicate,
) -> dict | None:
    for key in sorted(groups):
        bucket = groups[key]
        for idx, sample in enumerate(bucket):
            if predicate(sample):
                return bucket.pop(idx)
    return None


def _stratified_split(
    samples: list[dict],
    train_frac: float,
    dev_frac: float,
    rng: random.Random,
) -> tuple[list[dict], list[dict], list[dict]]:
    n = len(samples)
    n_train, n_dev, n_test = _split_counts(n=n, train_frac=train_frac, dev_frac=dev_frac)
    targets = {"train": n_train, "dev": n_dev, "test": n_test}
    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}

    groups: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for sample in samples:
        groups[_bucket_key(sample)].append(sample)
    for items in groups.values():
        rng.shuffle(items)

    # Seed dev/test with per-tool coverage. Prefer clarification-positive rows for dev
    # so clarification metrics are exercised even on small smoke-test splits.
    for split_name, prefer_clarification in (("dev", True), ("test", False)):
        for tool in TOOL_IDS:
            if len(splits[split_name]) >= targets[split_name]:
                break
            picked = _pop_coverage_sample(groups, tool, prefer_clarification)
            if picked is not None:
                splits[split_name].append(picked)

    is_runtime = any("runtime_bridge" in sample for sample in samples)
    if is_runtime:
        runtime_requirements = [
            lambda s: bool(s.get("runtime_bridge", {}).get("feedback_kinds")),
            lambda s: bool(s.get("runtime_bridge", {}).get("execution_return_count")),
            lambda s: bool(s.get("runtime_bridge", {}).get("clarification_resolved")),
        ]
        for split_name in ("dev", "test"):
            for predicate in runtime_requirements:
                if len(splits[split_name]) >= targets[split_name]:
                    break
                if any(predicate(sample) for sample in splits[split_name]):
                    continue
                picked = _pop_matching_sample(groups, predicate)
                if picked is not None:
                    splits[split_name].append(picked)

    remaining: list[dict] = []
    for key in sorted(groups):
        remaining.extend(groups[key])
    rng.shuffle(remaining)

    def choose_split() -> str:
        best_name = "train"
        best_score = (-1.0, -1)
        for split_name in ("train", "dev", "test"):
            deficit = targets[split_name] - len(splits[split_name])
            if deficit <= 0:
                continue
            target = max(targets[split_name], 1)
            score = (deficit / target, deficit)
            if score > best_score:
                best_name = split_name
                best_score = score
        return best_name

    for sample in remaining:
        splits[choose_split()].append(sample)

    return splits["train"], splits["dev"], splits["test"]


def _split_counts(n: int, train_frac: float, dev_frac: float) -> tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0

    test_frac = max(0.0, 1.0 - train_frac - dev_frac)
    raw = {
        "train": n * train_frac,
        "dev": n * dev_frac,
        "test": n * test_frac,
    }
    counts = {name: int(value) for name, value in raw.items()}
    assigned = sum(counts.values())
    remainders = sorted(
        ((raw[name] - counts[name], name) for name in ("train", "dev", "test")),
        reverse=True,
    )
    while assigned < n:
        for _, name in remainders:
            if assigned >= n:
                break
            counts[name] += 1
            assigned += 1

    if n >= 3:
        for split_name in ("dev", "test"):
            if counts[split_name] == 0 and raw[split_name] > 0:
                donor = max(("train", "dev", "test"), key=lambda name: counts[name])
                if donor != split_name and counts[donor] > 1:
                    counts[donor] -= 1
                    counts[split_name] += 1
    elif n == 2 and counts["dev"] == 0 and counts["train"] > 1:
        counts["train"] -= 1
        counts["dev"] += 1

    return counts["train"], counts["dev"], counts["test"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--easy", type=Path, default=None)
    p.add_argument("--mixed", type=Path, default=None)
    p.add_argument("--hardcases", type=Path, default=None)
    p.add_argument("--balance", type=Path, default=None)
    p.add_argument("--runtime-source-manifest", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stats-out", type=Path, required=True)
    p.add_argument("--trace-ledger-out", type=Path, default=None)
    p.add_argument("--raw-rows-out", type=Path, default=None)
    p.add_argument("--train", type=float, default=0.8)
    p.add_argument("--dev",   type=float, default=0.1)
    p.add_argument("--test",  type=float, default=0.1)
    p.add_argument("--seed",  type=int, default=42)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    trace_ledger: dict | None = None

    use_runtime = args.runtime_source_manifest is not None
    if use_runtime:
        runtime_rows, trace_ledger = build_runtime_round0_rows(args.runtime_source_manifest)
        inputs = {"runtime_exported_sessions": runtime_rows}
        per_dataset_stats = {name: _stats(s) for name, s in inputs.items()}
        pooled = _dedupe(runtime_rows)
    else:
        required_missing = [
            name for name, value in (
                ("--easy", args.easy),
                ("--mixed", args.mixed),
                ("--hardcases", args.hardcases),
                ("--balance", args.balance),
            )
            if value is None
        ]
        if required_missing:
            raise SystemExit(f"missing required synthetic inputs: {required_missing}")
        inputs = {
            "synthetic_easy":         _read_jsonl(args.easy),
            "synthetic_mixed":        _read_jsonl(args.mixed),
            "hard_cases":             _read_jsonl(args.hardcases),
            "tool_specific_balance":  _read_jsonl(args.balance),
        }
        per_dataset_stats = {name: _stats(s) for name, s in inputs.items()}

        pooled = []
        for s_list in inputs.values():
            pooled.extend(s_list)
        pooled = _dedupe(pooled)
    train, dev, test = _stratified_split(pooled, args.train, args.dev, rng)
    n = len(pooled)

    _write_jsonl(args.out_dir / "train.jsonl", train)
    _write_jsonl(args.out_dir / "dev.jsonl",   dev)
    _write_jsonl(args.out_dir / "test.jsonl",  test)
    if not use_runtime:
        _write_jsonl(args.out_dir / "hardcases.jsonl", inputs["hard_cases"])
    if args.raw_rows_out:
        _write_jsonl(args.raw_rows_out, pooled)
    if use_runtime and trace_ledger is not None and args.trace_ledger_out:
        split_by_row_id = {}
        for split_name, rows in (("train", train), ("dev", dev), ("test", test)):
            for row in rows:
                split_by_row_id[row["id"]] = split_name
        for mapping in trace_ledger.get("mappings", []):
            mapping["split"] = split_by_row_id.get(mapping["row_id"])
        args.trace_ledger_out.parent.mkdir(parents=True, exist_ok=True)
        args.trace_ledger_out.write_text(json.dumps(trace_ledger, ensure_ascii=False, indent=2))

    split_stats = {
        "train": _stats(train),
        "dev":   _stats(dev),
        "test":  _stats(test),
    }

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps({
        "per_dataset": per_dataset_stats,
        "splits":      split_stats,
        "total_after_dedup": n,
    }, ensure_ascii=False, indent=2))

    print(f"packed {n} unique samples -> train {len(train)} / dev {len(dev)} / test {len(test)}")
    print(f"stats -> {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

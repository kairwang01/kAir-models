"""Pack raw JSONL sources into processed shards + manifest.json per source.

For Round 1 we pack three sources into three sibling directories:
    data/processed/synthetic/easy/             <- data/raw/synthetic/synthetic_easy.jsonl
    data/processed/tool_specific/              <- data/raw/synthetic/tool_specific_balance.jsonl
    data/processed/runtime/runtime_enriched_v1/<- data/processed/runtime_round0/.../runtime_enriched_train.jsonl

Each output dir contains:
    shard_00.jsonl, shard_01.jsonl, ... (rows split into ~equal shards)
    manifest.json with: source_id, source_path, total_rows, shards[], sha256, packed_at_utc
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256_of_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(rows: list[dict[str, Any]], p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pack_source(
    *,
    source_id: str,
    raw_path: Path,
    out_dir: Path,
    rows_per_shard: int = 500,
) -> dict[str, Any]:
    """Read raw_path, split rows into shards under out_dir, write manifest.json.

    Returns the manifest dict.
    """
    raw_path = Path(raw_path).resolve()
    out_dir = Path(out_dir).resolve()
    rows = _read_jsonl(raw_path)
    n = len(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, Any]] = []
    if n == 0:
        # write an empty shard for shape completeness
        shard_path = out_dir / "shard_00.jsonl"
        shard_path.write_text("", encoding="utf-8")
        shards.append({"path": str(shard_path), "rows": 0, "sha256": _sha256_of_file(shard_path)})
    else:
        for i, start in enumerate(range(0, n, rows_per_shard)):
            shard_rows = rows[start : start + rows_per_shard]
            shard_path = out_dir / f"shard_{i:02d}.jsonl"
            _write_jsonl(shard_rows, shard_path)
            shards.append({
                "path": str(shard_path),
                "rows": len(shard_rows),
                "sha256": _sha256_of_file(shard_path),
            })

    manifest = {
        "schema": "kAir_models.training.source_manifest/v1",
        "source_id": source_id,
        "source_path": str(raw_path),
        "source_sha256": _sha256_of_file(raw_path) if raw_path.exists() else None,
        "rows_per_shard": rows_per_shard,
        "total_rows": n,
        "n_shards": len(shards),
        "shards": shards,
        "packed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return manifest


def load_manifest(out_dir: Path) -> dict[str, Any]:
    return json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))


def iter_rows_from_manifest(manifest: dict[str, Any]):
    for shard in manifest["shards"]:
        if shard["rows"] == 0:
            continue
        for line in Path(shard["path"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


__all__ = ["pack_source", "load_manifest", "iter_rows_from_manifest"]

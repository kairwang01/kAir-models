#!/usr/bin/env python3
"""CLI wrapper for src/kair_models/eval/score_baseline.py."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kair_models.eval.score_baseline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

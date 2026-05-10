#!/usr/bin/env python3
"""CLI wrapper for src/kair_models/inference/base_baseline_predict.py."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kair_models.inference.base_baseline_predict import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

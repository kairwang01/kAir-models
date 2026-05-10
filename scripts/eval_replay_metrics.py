#!/usr/bin/env python3
"""Thin CLI wrapper around kair_models.eval.eval_replay_metrics.main()."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kair_models.eval.eval_replay_metrics import main
if __name__ == "__main__":
    raise SystemExit(main())

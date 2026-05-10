#!/usr/bin/env python3
"""Thin CLI wrapper around kair_models.datasets.pack_round_data.main()."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kair_models.datasets.pack_round_data import main
if __name__ == "__main__":
    raise SystemExit(main())

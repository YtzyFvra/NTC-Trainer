#!/usr/bin/env python3
"""Wrapper: python tools/check_package.py <package_dir> [--mod-dir ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ntc_trainer.check import main

if __name__ == "__main__":
    raise SystemExit(main())

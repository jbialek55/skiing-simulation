#!/usr/bin/env python3
"""Główny punkt wejścia do symulatora zjazdów narciarzy (GUI oraz tryb wsadowy CLI)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from skiing_simulation.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

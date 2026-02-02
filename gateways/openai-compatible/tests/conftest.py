"""Conftest: make the hyphenated gateway dir importable as ``app``."""

import os
import sys

# tests/ -> gateway root (contains the ``app`` package)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

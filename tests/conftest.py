"""Test setup: make the repository root importable.

Running ``pytest tests/`` from the repo root does not put the root on
``sys.path`` by itself, so tests import the ``panel`` package through
this file. It only touches ``sys.path``; it never touches the network.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

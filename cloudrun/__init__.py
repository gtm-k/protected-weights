"""Thin Linux-first runner around the frozen quantlab modules (cloud32-v2).

Launcher-only code lives in ``cloudrun.launcher`` and is never shipped to a job.

Importing ``cloudrun`` checks the frozen files and protected bodies (PLAN.md amendment A1,
phase P2b) with ``quantlab/protected.py``. The checked files are read relative to this
package's location: the folder that holds ``cloudrun/`` must also hold every file of
``checked_files()`` in ``quantlab/protected.py``. The checker is loaded by its file path, so
the check imports neither the ``quantlab`` package nor torch. A missing checked file or a
changed one fails the import.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def load_checker(path: Path) -> ModuleType:
    """Load ``quantlab/protected.py`` from ``path`` without importing ``quantlab``."""
    spec = importlib.util.spec_from_file_location("_cloudrun_protected", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the protected-hash checker {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_protected(root: Path) -> None:
    """Check the tree under ``root``, the folder that holds ``cloudrun/`` and ``quantlab/``."""
    load_checker(root / "quantlab" / "protected.py").check_tree(root)


check_protected(Path(__file__).resolve().parent.parent)

"""Random seed helpers for reproducible experiments."""

from __future__ import annotations

import importlib
import random
from types import ModuleType


def _optional_import(name: str) -> ModuleType | None:
    """Import a module if installed, else return None."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def set_seed(seed: int) -> None:
    """Seed Python and installed numerical or deep learning libraries.

    Optional libraries are imported first: importing torch is slow, and
    seeding before that import leaves a window in which other threads can
    advance the global random state.
    """
    numpy = _optional_import("numpy")
    torch = _optional_import("torch")

    random.seed(seed)
    if numpy is not None:
        numpy.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

"""Random seed helpers for reproducible experiments."""

from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """Seed Python and installed numerical or deep learning libraries."""
    random.seed(seed)

    try:
        import numpy
    except ImportError:
        pass
    else:
        numpy.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

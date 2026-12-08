"""Tests for seed utilities."""

import random

from cfip.utils.seed import set_seed


def test_set_seed_matches_python_random_seed() -> None:
    """set_seed(17) leaves the global RNG in the same state as random.seed(17)."""
    set_seed(17)
    assert random.getstate() == random.Random(17).getstate()


def test_set_seed_makes_numpy_reproducible() -> None:
    import numpy as np

    set_seed(17)
    first = np.random.rand(3).tolist()
    set_seed(17)
    assert np.random.rand(3).tolist() == first

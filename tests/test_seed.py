"""Tests for seed utilities."""

import random

from cfip.utils.seed import set_seed


def test_set_seed_repeats_python_random_sequence() -> None:
    """Python random sequence is reproducible after resetting the seed."""
    set_seed(17)
    first = [random.random() for _ in range(3)]
    set_seed(17)
    assert [random.random() for _ in range(3)] == first

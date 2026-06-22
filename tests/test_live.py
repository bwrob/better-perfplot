"""Unit tests for live plotting functionality."""

from typing import cast

import numpy as np

import perfplot


def test_live() -> None:
    """Test running the live plot feature."""
    def kernel(a: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.c_[a, a])

    def setup(n: int) -> np.ndarray:
        return np.random.default_rng().random(n)

    kernels = [kernel]
    r = [2**k for k in range(4)]

    perfplot.live(
        setup=setup,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
    )

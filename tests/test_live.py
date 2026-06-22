"""Unit tests for live plotting functionality."""

import numpy as np

import perfplot


def test_live() -> None:
    """Test running the live plot feature."""
    kernels = [lambda a: np.c_[a, a]]
    r = [2**k for k in range(4)]

    perfplot.live(
        setup=lambda n: np.random.default_rng().random(n),
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
    )

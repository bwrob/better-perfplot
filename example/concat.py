# ruff: noqa: DOC201
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportAny=false
"""Example demonstrating how to benchmark different numpy concatenation methods."""

import numpy as np

import perfplot


def c_(a: np.ndarray) -> np.ndarray:
    """Concatenate column-wise using np.c_."""
    return np.c_[a, a]


def stack(a: np.ndarray) -> np.ndarray:
    """Stack and transpose."""
    return np.stack([a, a]).T


def vstack(a: np.ndarray) -> np.ndarray:
    """Vstack and transpose."""
    return np.vstack([a, a]).T


def column_stack(a: np.ndarray) -> np.ndarray:
    """Concatenate column-wise using np.column_stack."""
    return np.column_stack([a, a])


def concat(a: np.ndarray) -> np.ndarray:
    """Concatenate using np.concatenate."""
    return np.concatenate([a[:, None], a[:, None]], axis=1)


perfplot.show(
    setup=np.random.rand,
    kernels=[c_, stack, vstack, column_stack, concat],
    labels=["c_", "stack", "vstack", "column_stack", "concat"],
    n_range=[2**k for k in range(15)],
    xlabel="len(a)",
)

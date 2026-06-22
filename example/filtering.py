"""Example comparing different ways to filter elements from numpy arrays."""

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np

import perfplot

THRESHOLD = 0.5


def boolean_indexing(a: np.ndarray) -> np.ndarray:
    """Filter elements using boolean indexing.

    Returns
    -------
    np.ndarray
        The filtered array.

    """
    return a[a > THRESHOLD]


def np_where(a: np.ndarray) -> np.ndarray:
    """Filter elements using np.where.

    Returns
    -------
    np.ndarray
        The filtered array.

    """
    indices = cast("Callable[..., tuple[np.ndarray, ...]]", np.where)(
        a > THRESHOLD
    )
    return a[indices]


def list_comprehension(a: np.ndarray) -> list[float]:
    """Filter elements using list comprehension.

    Returns
    -------
    list[float]
        The filtered list.

    """
    return [x for x in cast(list[float], a.tolist()) if x > THRESHOLD]


def setup(n: int) -> np.ndarray:
    """Prepare a 1D float array of size n.

    Returns
    -------
    np.ndarray
        The prepared array.

    """
    return np.random.default_rng().random(n)


if __name__ == "__main__":
    # We set equality_check=None because list comprehension returns a list
    # while numpy functions return arrays.
    perfplot.show(
        setup=setup,
        kernels=[boolean_indexing, np_where, list_comprehension],
        labels=["boolean indexing", "np.where", "list comprehension"],
        n_range=[2**k for k in range(2, 16)],
        xlabel="Number of elements",
        equality_check=None,
    )

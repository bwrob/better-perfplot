"""Example comparing performance of different ways to square numpy arrays."""

from typing import cast

import numpy as np

import perfplot


def exp_operator(a: np.ndarray) -> np.ndarray:
    """Square elements using ** 2.

    Returns
    -------
    np.ndarray
        The squared array.

    """
    return a**2


def np_square(a: np.ndarray) -> np.ndarray:
    """Square elements using np.square.

    Returns
    -------
    np.ndarray
        The squared array.

    """
    return np.square(a)


def list_comprehension(a: np.ndarray) -> list[float]:
    """Square elements using a list comprehension.

    Returns
    -------
    list[float]
        The squared list.

    """
    return [x**2 for x in cast(list[float], a.tolist())]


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
    # while numpy functions return arrays of different types (floats vs float64).
    perfplot.show(
        setup=setup,
        kernels=[exp_operator, np_square, list_comprehension],
        labels=["a ** 2", "np.square(a)", "[x**2 for x in a]"],
        n_range=[2**k for k in range(2, 16)],
        xlabel="Number of elements",
        equality_check=None,
    )

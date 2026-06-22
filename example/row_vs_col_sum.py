"""Example comparing row-wise vs column-wise summation of 2D numpy arrays."""

import numpy as np

import perfplot


def sum_rows(a: np.ndarray) -> np.ndarray:
    """Sum row-wise.

    Returns
    -------
    np.ndarray
        The row sums.

    """
    return np.sum(a, axis=1)


def sum_cols(a: np.ndarray) -> np.ndarray:
    """Sum column-wise.

    Returns
    -------
    np.ndarray
        The column sums.

    """
    return np.sum(a, axis=0)


def setup(n: int) -> np.ndarray:
    """Prepare a square 2D array of size n x n.

    Returns
    -------
    np.ndarray
        The prepared square array.

    """
    return np.random.default_rng().random((n, n))


if __name__ == "__main__":
    # We set equality_check=None because row-wise and column-wise sums
    # return different values and cannot be compared directly.
    perfplot.show(
        setup=setup,
        kernels=[sum_rows, sum_cols],
        labels=["sum rows (axis=1)", "sum cols (axis=0)"],
        n_range=[2**k for k in range(2, 12)],
        xlabel="n (size of n x n array)",
        equality_check=None,
    )

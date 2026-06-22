"""Example demonstrating how to benchmark different numpy concatenation methods."""

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np

import perfplot


def c_(a: np.ndarray) -> np.ndarray:
    """Concatenate column-wise using np.c_.

    Returns
    -------
    np.ndarray
        The concatenated array.

    """
    return cast(np.ndarray, np.c_[a, a])


def stack(a: np.ndarray) -> np.ndarray:
    """Stack and transpose.

    Returns
    -------
    np.ndarray
        The stacked and transposed array.

    """
    stack_fn = cast("Callable[[list[np.ndarray]], np.ndarray]", np.stack)
    return cast(np.ndarray, stack_fn([a, a]).T)


def vstack(a: np.ndarray) -> np.ndarray:
    """Vstack and transpose.

    Returns
    -------
    np.ndarray
        The vertically stacked and transposed array.

    """
    vstack_fn = cast("Callable[[list[np.ndarray]], np.ndarray]", np.vstack)
    return cast(np.ndarray, vstack_fn([a, a]).T)


def column_stack(a: np.ndarray) -> np.ndarray:
    """Concatenate column-wise using np.column_stack.

    Returns
    -------
    np.ndarray
        The column-stacked array.

    """
    col_stack_fn = cast(
        "Callable[[list[np.ndarray]], np.ndarray]", np.column_stack
    )
    return col_stack_fn([a, a])


def concat(a: np.ndarray) -> np.ndarray:
    """Concatenate using np.concatenate.

    Returns
    -------
    np.ndarray
        The concatenated array.

    """
    concat_fn = cast(
        "Callable[[list[np.ndarray], int], np.ndarray]", np.concatenate
    )
    return concat_fn([a[:, None], a[:, None]], 1)


perfplot.show(
    setup=np.random.rand,
    kernels=[c_, stack, vstack, column_stack, concat],
    labels=["c_", "stack", "vstack", "column_stack", "concat"],
    n_range=[2**k for k in range(15)],
    xlabel="len(a)",
)

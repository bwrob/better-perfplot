"""Unit tests for the perfplot module."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest

import perfplot
from perfplot._main import PerfplotData


def kernel_c(a: np.ndarray) -> np.ndarray:
    """Concatenate helper kernel.

    Returns
    -------
    np.ndarray
        The concatenated helper array.

    """
    return cast(np.ndarray, np.c_[a, a])


kernels = [kernel_c]
r = [2**k for k in range(4)]


def setup_rand(n: int) -> np.ndarray:
    """Generate random setup array.

    Returns
    -------
    np.ndarray
        Random floats array.

    """
    return np.random.default_rng().random(n)


def test0() -> None:
    """Test performance plotting with default parameters."""
    perfplot.show(
        setup=setup_rand,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
    )


def test1() -> None:
    """Test performance plotting with log scales."""
    perfplot.show(
        setup=setup_rand,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
        logx=True,
        logy=False,
    )


def test2() -> None:
    """Test bench command with random data."""
    _ = perfplot.bench(
        setup=setup_rand,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
    )


def test3() -> None:
    """Test performance plotting with custom setup function."""

    def setup(n: object) -> np.ndarray:
        if not isinstance(n, int):
            msg = "n is not an int"
            raise TypeError(msg)
        return np.random.default_rng().random(n)

    perfplot.show(
        setup=setup,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
        logx=True,
        logy=True,
    )


def test_no_labels() -> None:
    """Test plot when no labels are explicitly supplied."""
    perfplot.plot(
        setup=setup_rand,
        kernels=kernels,
        n_range=r,
        xlabel="len(a)",
    )


# (expected_unit, time in nanoseconds, expected_timing, time_unit) format
@pytest.mark.parametrize(
    ("exp_unit", "time_ns", "time_unit"),
    [
        # Almost a millisecond
        ("us", 9.999e5, "auto"),
        # Equal exactly to a millisecond
        ("ms", 1e6, "auto"),
        # Over 1 second
        ("s", 1.5e9, "auto"),
        # Checking if providing 's' for time_unit yields seconds
        ("s", 1e9, "s"),
    ],
)
def test_automatic_scale(exp_unit: str, time_ns: float, time_unit: str) -> None:
    """Test that the automatic scaling correctly selects the SI prefix.

    Raises
    ------
    AssertionError
        If the unit is not found or is incorrect.

    """
    timings = np.full((1, 1), time_ns * 1.0e-9)

    data = PerfplotData(
        n_range=[1],
        timings_s=timings,
        labels=["."],  # Suppress no handle error
        xlabel="",
        title="",
        flop=None,
    )
    # Has the correct unit been applied to the y_label?
    data.plot(time_unit=time_unit)
    ax = plt.gca()

    # Regular Expression that retrieves the plot unit from label
    unit_re = re.compile(r"\[([musn]?[s])\]")
    m = unit_re.search(ax.get_ylabel())
    if m is None:
        msg = "No unit found in y-label"
        raise AssertionError(msg)
    plot_unit = m.groups()[0]
    if plot_unit != exp_unit:
        msg_err = f"Expected unit {exp_unit}, got {plot_unit}"
        raise AssertionError(msg_err)


def test_save() -> None:
    """Test saving a performance plot to disk."""
    perfplot.save(
        "out.png",
        setup=setup_rand,
        kernels=kernels,
        n_range=r,
        xlabel="len(a)",
        relative_to=0,
    )


def test_flops() -> None:
    """Test performance plotting with flops counter."""
    def flops_count(n: int) -> float:
        return float(n)

    perfplot.show(
        setup=setup_rand,
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
        flops=flops_count,
    )


def test_no_setup() -> None:
    """Test show command with empty setups list."""
    perfplot.show(kernels=[], n_range=r)


def test_n_setups() -> None:
    """Test show command with multiple setups."""
    setups = [setup_rand] * len(kernels)
    perfplot.show(setup=setups, kernels=kernels, n_range=r)


def test_return_tuples() -> None:
    """Test benchmarking kernels that return tuple values."""

    def setup(n: int) -> tuple[np.ndarray, np.ndarray]:
        return np.ones(n), np.full(n + 2, 3.1)

    def times(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 2 * a, 3 * b

    def times_reversed(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return a * 2, b * 3

    perfplot.show(
        setup=setup,
        kernels=[times, times_reversed],
        n_range=[2**k for k in range(3)],
    )


def test_lookup_benchmark() -> None:
    """Test lookup performance benchmarking for list vs set."""
    def setup_list(n: int) -> list[int]:
        return list(range(n))

    def setup_set(n: int) -> set[int]:
        return set(range(n))

    def list_lookup(lst: list[int]) -> bool:
        return -1 in lst

    def set_lookup(st: set[int]) -> bool:
        return -1 in st

    perfplot.show(
        setup=[setup_list, setup_set],
        kernels=[list_lookup, set_lookup],
        labels=["list", "set"],
        n_range=[2**k for k in range(2, 6)],
        xlabel="Number of elements",
    )


def test_sum_benchmark() -> None:
    """Test performance benchmarking for row vs col matrix summation."""
    def sum_rows(a: np.ndarray) -> np.ndarray:
        return np.sum(a, axis=1)

    def sum_cols(a: np.ndarray) -> np.ndarray:
        return np.sum(a, axis=0)

    def setup_2d(n: int) -> np.ndarray:
        return np.random.default_rng().random((n, n))

    perfplot.show(
        setup=setup_2d,
        kernels=[sum_rows, sum_cols],
        labels=["sum rows", "sum cols"],
        n_range=[2**k for k in range(2, 6)],
        xlabel="n",
        equality_check=None,
    )


def test_square_benchmark() -> None:
    """Test performance benchmarking for squaring array elements."""
    def exp_operator(a: np.ndarray) -> np.ndarray:
        return a**2

    def np_square(a: np.ndarray) -> np.ndarray:
        return np.square(a)

    def list_comprehension_sq(a: np.ndarray) -> list[float]:
        return [x**2 for x in cast(list[float], a.tolist())]

    def setup_1d(n: int) -> np.ndarray:
        return np.random.default_rng().random(n)

    perfplot.show(
        setup=setup_1d,
        kernels=[exp_operator, np_square, list_comprehension_sq],
        labels=["a ** 2", "np.square(a)", "[x**2 for x in a]"],
        n_range=[2**k for k in range(2, 6)],
        xlabel="Number of elements",
        equality_check=None,
    )


def test_filter_benchmark() -> None:
    """Test performance benchmarking for filtering array elements."""
    threshold = 0.5

    def boolean_indexing(a: np.ndarray) -> np.ndarray:
        return a[a > threshold]

    def np_where(a: np.ndarray) -> np.ndarray:
        indices = cast(
            "Callable[..., tuple[np.ndarray, ...]]", np.where
        )(a > threshold)
        return a[indices]

    def list_comprehension_filter(a: np.ndarray) -> list[float]:
        return [x for x in cast(list[float], a.tolist()) if x > threshold]

    def setup_1d(n: int) -> np.ndarray:
        return np.random.default_rng().random(n)

    perfplot.show(
        setup=setup_1d,
        kernels=[boolean_indexing, np_where, list_comprehension_filter],
        labels=["boolean indexing", "np.where", "list comprehension"],
        n_range=[2**k for k in range(2, 6)],
        xlabel="Number of elements",
        equality_check=None,
    )

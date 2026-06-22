# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportAny=false, reportMissingTypeArgument=false, reportUnusedCallResult=false, reportUnknownLambdaType=false, reportUntypedFunctionDecorator=false
"""Unit tests for the perfplot module."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pytest

import perfplot
from perfplot._main import PerfplotData

kernels = [lambda a: np.c_[a, a]]
r = [2**k for k in range(4)]


def test0() -> None:
    """Test performance plotting with default parameters."""
    perfplot.show(
        setup=lambda n: np.random.default_rng().random(n),
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
    )


def test1() -> None:
    """Test performance plotting with log scales."""
    perfplot.show(
        setup=lambda n: np.random.default_rng().random(n),
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
        logx=True,
        logy=False,
    )


def test2() -> None:
    """Test bench command with random data."""
    perfplot.bench(
        setup=lambda n: np.random.default_rng().random(n),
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
        setup=lambda n: np.random.default_rng().random(n),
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
        setup=lambda n: np.random.default_rng().random(n),
        kernels=kernels,
        n_range=r,
        xlabel="len(a)",
        relative_to=0,
    )


def test_flops() -> None:
    """Test performance plotting with flops counter."""
    perfplot.show(
        setup=lambda n: np.random.default_rng().random(n),
        kernels=kernels,
        labels=["c_"],
        n_range=r,
        xlabel="len(a)",
        flops=lambda n: n,
    )


def test_no_setup() -> None:
    """Test show command with empty setups list."""
    perfplot.show(kernels=[], n_range=r)


def test_n_setups() -> None:
    """Test show command with multiple setups."""
    setups = [lambda n: np.random.default_rng().random(n)] * len(kernels)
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

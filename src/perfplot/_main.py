"""Performance plotting module for Python code snippets."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false, reportAny=false, reportImplicitOverride=false, reportUnusedCallResult=false

from __future__ import annotations

import io
import time
import timeit
from typing import TYPE_CHECKING, Literal, cast, final

import matplotlib.pyplot as plt
import matplotx
import numpy as np
import numpy.typing as npt
from matplotlib import animation
from rich.console import Console
from rich.progress import Progress, TaskID
from rich.table import Table

from ._exceptions import PerfplotError, PerfplotRuntimeError, PerfplotValueError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.lines import Line2D

plt.style.use(matplotx.styles.duftify(matplotx.styles.tab20r))

# Orders of Magnitude for SI time units in {unit: magnitude} format
si_time = {
    "s": 1e0,  # second
    "ms": 1e-3,  # millisecond
    "us": 1e-6,  # microsecond
    "ns": 1e-9,  # nanosecond
}

LOG_TOLERANCE = 1.0e-5
REL_DIFF_TOLERANCE = 0.1


def default_equality_check(a: object, b: object) -> bool | np.bool_:
    """Check if two objects are equal, with fallback to np.allclose.

    Parameters
    ----------
    a : object
        The first object.
    b : object
        The second object.

    Returns
    -------
    bool | np.bool_
        True if equal, False otherwise.

    """
    if isinstance(a, str):
        return a == b

    return np.allclose(a, b)


def _auto_time_unit(time_s: float) -> str:
    """Automatically obtains a readable time unit.

    This uses the same algorithm as the timeit module. It converts the minimum
    measured execution time into SI second and iterates over the plausible SI
    time units (s, ms, us, ns) to find the first one whose magnitude is smaller
    than the minimum execution time.

    Parameters
    ----------
    time_s : float
        The minimum measured execution time in seconds.

    Returns
    -------
    str
        The time unit abbreviation.

    Raises
    ------
    PerfplotValueError
        If the time unit cannot be determined.

    """
    time_unit = None
    for unit, magnitude in si_time.items():
        if time_s >= magnitude:
            time_unit = unit
            break
    if time_unit is None:
        msg = "Could not determine time unit"
        raise PerfplotValueError(msg)
    return time_unit


@final
class PerfplotData:
    """Container for performance benchmark data."""

    n_range: npt.NDArray[np.float64]
    timings_s: npt.NDArray[np.float64]
    flop: npt.NDArray[np.float64] | None
    labels: list[str]
    xlabel: str | None
    title: str | None

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        n_range: list[int] | list[np.ndarray] | np.ndarray,
        timings_s: npt.NDArray[np.float64],
        flop: npt.NDArray[np.float64] | None,
        labels: list[str],
        xlabel: str | None,
        title: str | None,
    ) -> None:
        """Initialize the PerfplotData object."""
        self.n_range = np.asarray(n_range)
        self.timings_s = timings_s
        self.flop = flop
        self.labels = labels
        self.xlabel = xlabel
        self.title = title

    def _get_scales(
        self,
        *,
        logx: str | bool,
        logy: str | bool,
        relative_to: int | None,
    ) -> tuple[bool, bool]:
        """Determine whether logx and logy scales should be used.

        Returns
        -------
        tuple[bool, bool]
            The logx and logy configuration.

        """
        logx_val = logx
        if logx == "auto":
            if np.any(self.n_range <= 0):
                logx_val = False
            else:
                log_n_range = np.log(self.n_range)
                linlog = np.linspace(log_n_range[0], log_n_range[-1], len(log_n_range))
                rel_diff = (log_n_range - linlog)[1:-1] / log_n_range[1:-1]
                logx_val = bool(np.all(np.abs(rel_diff) <= REL_DIFF_TOLERANCE))

        logy_val = logy
        if logy == "auto":
            logy_val = (
                False
                if relative_to is not None or self.flop is not None
                else bool(logx_val)
            )

        return bool(logx_val), bool(logy_val)

    @staticmethod
    def _get_plot_function(*, logx: bool, logy: bool) -> Callable[..., list[Line2D]]:
        """Get the appropriate plotting function based on scales.

        Returns
        -------
        Callable
            The matplotlib plotting function.

        """
        if logx and logy:
            return plt.loglog
        if logx:
            return plt.semilogx
        if logy:
            return plt.semilogy
        return plt.plot

    def _plot_timings(
        self,
        plotfun: Callable[..., list[Line2D]],
        time_unit: str,
        relative_to: int | None,
    ) -> str:
        """Plot the timings and return the y-label.

        Returns
        -------
        str
            The y-label text.

        Raises
        ------
        PerfplotValueError
            If time_unit is invalid.

        """
        if relative_to is None:
            if time_unit == "auto":
                time_unit = _auto_time_unit(np.min(self.timings_s))
            elif time_unit not in si_time:
                msg = f"Provided `time_unit` '{time_unit}' is not valid"
                raise PerfplotValueError(msg)

            scaled_timings = self.timings_s / si_time[time_unit]
            ylabel = f"Runtime [{time_unit}]"
        else:
            scaled_timings = self.timings_s / self.timings_s[relative_to]
            ylabel = f"Runtime\nrelative to {self.labels[relative_to]}"

        for t, label in zip(scaled_timings, self.labels, strict=False):
            plotfun(self.n_range, t, label=label)

        return ylabel

    def _plot_flops(
        self, plotfun: Callable[..., list[Line2D]], relative_to: int | None
    ) -> None:
        """Plot the FLOPS computed.

        Raises
        ------
        PerfplotError
            If flops are not defined.

        """
        if self.flop is None:
            msg = "flops is not defined"
            raise PerfplotError(msg)
        if relative_to is None:
            flops = self.flop / self.timings_s
            plt.title("FLOPS")
        else:
            flops = self.timings_s[relative_to] / self.timings_s
            plt.title(f"FLOPS relative to {self.labels[relative_to]}")

        for fl, label in zip(flops, self.labels, strict=False):
            plotfun(self.n_range, fl, label=label)

    def plot(
        self,
        time_unit: str = "s",
        relative_to: int | None = None,
        *,
        logx: str | bool = "auto",
        logy: str | bool = "auto",
    ) -> None:
        """Plot the benchmarking data."""
        logx_val, logy_val = self._get_scales(
            logx=logx, logy=logy, relative_to=relative_to
        )
        plotfun = self._get_plot_function(logx=logx_val, logy=logy_val)

        if self.flop is None:
            ylabel = self._plot_timings(plotfun, time_unit, relative_to)
            matplotx.ylabel_top(ylabel)
        else:
            self._plot_flops(plotfun, relative_to)

        if self.xlabel:
            plt.xlabel(self.xlabel)
        if self.title:
            plt.title(self.title)
        if relative_to is not None and not logy_val:
            plt.gca().set_ylim(bottom=0.0)

        matplotx.line_labels()

    def show(
        self,
        time_unit: str = "s",
        relative_to: int | None = None,
        *,
        logx: str | bool = "auto",
        logy: str | bool = "auto",
    ) -> None:
        """Show the performance plot."""
        self.plot(
            time_unit=time_unit,
            relative_to=relative_to,
            logx=logx,
            logy=logy,
        )
        plt.show()

    def save(  # noqa: PLR0913
        self,
        filename: str | io.BytesIO,
        *,
        transparent: bool = True,
        bbox_inches: str = "tight",
        time_unit: str = "s",
        relative_to: int | None = None,
        logx: str | bool = "auto",
        logy: str | bool = "auto",
    ) -> None:
        """Save the performance plot to a file."""
        self.plot(
            time_unit=time_unit,
            relative_to=relative_to,
            logx=logx,
            logy=logy,
        )
        plt.savefig(filename, transparent=transparent, bbox_inches=bbox_inches)
        plt.close()

    def __repr__(self) -> str:
        """Return a string representation of the data as a table.

        Returns
        -------
        str
            The formatted table.

        """
        table = Table(show_header=True)
        table.add_column("n")
        for label in self.labels:
            table.add_column(label)

        for n, t in zip(self.n_range, self.timings_s.T, strict=False):
            lst = [str(n)] + [str(tt) for tt in t]
            table.add_row(*lst)

        f = io.StringIO()
        console = Console(file=f)
        console.print(table)
        return f.getvalue()


@final
class Bench:
    """Iterator to execute the benchmark steps."""

    setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None
    kernels: Sequence[Callable[..., object]]
    equality_check: Callable[[object, object], bool | np.bool_] | None
    n_range: list[np.ndarray]
    target_time_per_measurement: float
    max_time: float | None
    labels: list[str]
    cutoff_reached: npt.NDArray[np.bool_]
    callback: Callable[[], None] | None
    idx: int

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None,
        kernels: Sequence[Callable[..., object]],
        equality_check: Callable[[object, object], bool | np.bool_] | None,
        n_range: list[int] | list[np.ndarray] | np.ndarray,
        target_time_per_measurement: float,
        max_time: float | None,
        labels: list[str],
        cutoff_reached: npt.NDArray[np.bool_],
        callback: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the Bench iterator.

        Raises
        ------
        PerfplotValueError
            If n_range shape is not 1D.

        """
        self.setup = setup
        self.kernels = kernels
        self.equality_check = equality_check
        if len(np.asarray(n_range).shape) != 1:
            msg = "n_range must be a 1D array-like object"
            raise PerfplotValueError(msg)
        self.n_range = [np.array(item) for item in n_range]
        self.target_time_per_measurement = target_time_per_measurement
        self.max_time = max_time
        self.labels = labels
        self.cutoff_reached = cutoff_reached
        self.callback = callback

        self.idx = 0

    def __iter__(self) -> Bench:
        """Return the iterator object.

        Returns
        -------
        Bench
            The iterator itself.

        """
        return self

    def _check_equality(self, reference: object, val: object, k: int) -> None:
        """Verify that the value matches the reference object using equality_check.

        Raises
        ------
        PerfplotError
            If equality check fails or is invalid.

        """
        if not self.equality_check:
            return
        if isinstance(reference, tuple):
            if not isinstance(val, tuple) or len(reference) != len(val):
                msg_1 = (
                    "Equality check failure.\n"
                    f"{self.labels[0]}:\n"
                    f"{reference}:\n\n"
                    f"{self.labels[k]}:\n"
                    f"{val}:\n"
                )
                raise PerfplotError(msg_1)
            for r, v in zip(reference, val, strict=False):
                try:
                    eq = self.equality_check(r, v)
                except TypeError as err:
                    msg_0 = (
                        "Error in equality_check. "
                        "Try setting equality_check=None."
                    )
                    raise PerfplotError(msg_0) from err
                if not eq:
                    msg_1 = (
                        "Equality check failure.\n"
                        f"{self.labels[0]}:\n"
                        f"{reference}:\n\n"
                        f"{self.labels[k]}:\n"
                        f"{val}:\n"
                    )
                    raise PerfplotError(msg_1)
        else:
            try:
                is_equal = self.equality_check(reference, val)
            except TypeError as err:
                msg_0 = (
                    "Error in equality_check. "
                    "Try setting equality_check=None."
                )
                raise PerfplotError(msg_0) from err

            if not is_equal:
                msg_1 = (
                    "Equality check failure.\n"
                    f"{self.labels[0]}:\n"
                    f"{reference}:\n\n"
                    f"{self.labels[k]}:\n"
                    f"{val}:\n"
                )
                raise PerfplotError(msg_1)

    @staticmethod
    def _measure_kernel(
        kernel: Callable[..., object], data: tuple[object, ...]
    ) -> tuple[float, object]:
        """Measure the execution time of running a kernel once.

        Returns
        -------
        tuple[float, object]
            The measured time and the return value of the kernel.

        Raises
        ------
        PerfplotRuntimeError
            If the measured time is 0 ns.

        """
        t0_ns = time.perf_counter_ns()
        val = kernel(*data)
        t1_ns = time.perf_counter_ns()
        t_ns = float(t1_ns - t0_ns)

        if t_ns == 0:
            msg = "Measured 0 ns for a function call. Try again?"
            raise PerfplotRuntimeError(msg)

        return t_ns, val

    def _process_kernel(
        self,
        k: int,
        kernel: Callable[..., object],
        n: int,
        reference: object,
        data: tuple[object, ...],
    ) -> tuple[float, object]:
        """Process a single kernel run and check its equality.

        Returns
        -------
        tuple[float, object]
            The timing and the value computed.

        """
        if self.cutoff_reached[k]:
            if self.callback is not None:
                self.callback()
            return np.nan, None

        if isinstance(self.setup, list):
            setup_res = self.setup[k](n)
            data = setup_res if isinstance(setup_res, tuple) else (setup_res,)

        t_ns, val = self._measure_kernel(kernel, data)

        if k == 0:
            reference = val
        else:
            self._check_equality(reference, val, k)

        remaining_time_ns = int(self.target_time_per_measurement / si_time["ns"])

        if self.max_time is not None and t_ns * si_time["ns"] > self.max_time:
            self.cutoff_reached[k] = True

        remaining_time_ns -= int(t_ns)
        repeat = remaining_time_ns // int(t_ns)
        if repeat > 0:
            t2 = _b(data, kernel, repeat)
            t_ns = min(t_ns, t2)

        if self.callback is not None:
            self.callback()

        return t_ns, val

    def __next__(self) -> np.ndarray:
        """Run the next step of the benchmark and yield timings.

        Returns
        -------
        np.ndarray
            The benchmark timings.

        Raises
        ------
        StopIteration
            If there are no more steps.

        """
        if self.idx >= len(self.n_range):
            raise StopIteration

        n = int(self.n_range[self.idx])
        self.idx += 1

        data: tuple[object, ...] = ()
        if callable(self.setup):
            setup_res = self.setup(n)
            data = setup_res if isinstance(setup_res, tuple) else (setup_res,)

        reference = None
        timings = []
        for k, kernel in enumerate(self.kernels):
            t_ns, val = self._process_kernel(k, kernel, n, reference, data)
            if k == 0:
                reference = val
            timings.append(t_ns)

        return np.array(timings) * 1.0e-9


def _b(data: tuple[object, ...], kernel: Callable[..., object], repeat: int) -> float:
    """Measure timing by repeating execution.

    Returns
    -------
    float
        The minimum measured execution time.

    Raises
    ------
    PerfplotRuntimeError
        If the measurements failed.

    """
    number = 1
    required_timing_ns = 10
    min_timing_ns = 0
    tm = None

    while min_timing_ns <= required_timing_ns:
        tm = np.array(
            timeit.repeat(
                stmt=lambda: kernel(*data),
                repeat=repeat,
                number=number,
                timer=time.perf_counter_ns,
            )
        )
        min_timing_ns = np.min(tm)
        tm //= number
        allowance = 0.2
        max_factor = 100
        factor = max_factor
        if min_timing_ns > 0:
            # The next expression mathematically represents the minimum of max_factor
            # and (required_timing_ns / min_timing_ns + allowance),
            # avoiding division by 0 if min_timing_ns is too small.
            factor = (
                required_timing_ns / min_timing_ns + allowance
                if min_timing_ns > required_timing_ns / (max_factor - allowance)
                else max_factor
            )

        number = int(factor * number) + 1

    if tm is None:
        msg = "tm is None"
        raise PerfplotRuntimeError(msg)
    return np.min(tm)


@final
class LivePlotRunner:
    """Class to manage running the live animation plot."""

    setup: Callable[[int], object]
    kernels: Sequence[Callable[..., object]]
    n_range: list[np.ndarray]
    labels: list[str]
    xlabel: str | None
    target_time_per_measurement: float
    max_time: float | None
    equality_check: Callable[[object, object], bool | np.bool_] | None
    show_progress: bool
    logx: bool
    logy: bool
    progress: Progress
    task1: TaskID | None
    task2: TaskID | None
    xdata: list[np.ndarray]
    ydata: list[list[float]]
    lines: list[Line2D]

    def __init__(  # noqa: PLR0913
        self,
        *,
        setup: Callable[[int], object],
        kernels: Sequence[Callable[..., object]],
        n_range: list[np.ndarray],
        labels: list[str],
        xlabel: str | None,
        target_time_per_measurement: float,
        max_time: float | None,
        equality_check: Callable[[object, object], bool | np.bool_] | None,
        show_progress: bool,
        logx: bool,
        logy: bool,
    ) -> None:
        """Initialize the LivePlotRunner."""
        self.setup = setup
        self.kernels = kernels
        self.n_range = n_range
        self.labels = labels
        self.xlabel = xlabel
        self.target_time_per_measurement = target_time_per_measurement
        self.max_time = max_time
        self.equality_check = equality_check
        self.show_progress = show_progress
        self.logx = logx
        self.logy = logy

        self.progress = Progress()
        self.task1 = None
        self.task2 = None
        self.xdata = []
        self.ydata = [[] for _ in range(len(kernels))]
        self.lines = []

    def init(self) -> list[Line2D]:
        """Initialize lines for animation.

        Returns
        -------
        list[Line2D]
            The matplotlib lines.

        """
        for line, yd in zip(self.lines, self.ydata, strict=False):
            line.set_data(self.xdata, yd)
        return self.lines

    def run(self, data: np.ndarray) -> list[Line2D]:
        """Update animation data for each step.

        Returns
        -------
        list[Line2D]
            The updated matplotlib lines.

        """
        for t, yd in zip(data, self.ydata, strict=False):
            yd.append(t)

        self.xdata = self.n_range[: len(self.ydata[0])]

        if len(self.xdata) > 1:
            ax = plt.gca()
            ax.set_xlim(float(np.nanmin(self.xdata)), float(np.nanmax(self.xdata)))

        yd = np.asarray(self.ydata)
        if yd.size > 1:
            ax = plt.gca()
            ax.set_ylim(float(np.nanmin(yd)), float(np.nanmax(yd)))

        plt.gca().figure.canvas.draw()

        for line, yd in zip(self.lines, self.ydata, strict=False):
            line.set_data(self.xdata, yd)

        if self.show_progress and self.task1 is not None and self.task2 is not None:
            self.progress.update(self.task1, advance=1)
            self.progress.reset(self.task2)
        return self.lines

    def callback(self) -> None:
        """Update kernel progress."""
        if self.show_progress and self.task2 is not None:
            self.progress.update(self.task2, advance=1)

    def start(self) -> None:
        """Start the live animation."""
        with self.progress as progress:
            if self.show_progress:
                self.task1 = progress.add_task("Overall", total=len(self.n_range))
                self.task2 = progress.add_task("Kernels", total=len(self.kernels))

            fig, ax = plt.subplots()

            if self.logx and self.logy:
                plotfun = ax.loglog
            elif self.logx:
                plotfun = ax.semilogx
            elif self.logy:
                plotfun = ax.semilogy
            else:
                plotfun = ax.plot

            self.lines = [plotfun([], [], label=label)[0] for label in self.labels]

            _ = ax.legend()
            matplotx.ylabel_top("Runtime [s]")
            if self.xlabel:
                _ = ax.set_xlabel(self.xlabel)

            bench_obj = Bench(
                self.setup,
                self.kernels,
                self.equality_check,
                self.n_range,
                self.target_time_per_measurement,
                self.max_time,
                self.labels,
                cutoff_reached=np.zeros(len(self.n_range), dtype=bool),
                callback=self.callback,
            )
            _ = animation.FuncAnimation(
                fig, self.run, bench_obj, interval=10, init_func=self.init, repeat=False
            )

            plt.show()


def _live_plot_impl(  # noqa: PLR0913
    *,
    setup: Callable[[int], object],
    kernels: Sequence[Callable[..., object]],
    n_range: list[np.ndarray],
    labels: list[str],
    xlabel: str | None,
    target_time_per_measurement: float,
    max_time: float | None,
    equality_check: Callable[[object, object], bool | np.bool_] | None,
    show_progress: bool,
    logx: bool,
    logy: bool,
) -> None:
    """Run the live animation plot (internal implementation)."""
    runner = LivePlotRunner(
        setup=setup,
        kernels=kernels,
        n_range=n_range,
        labels=labels,
        xlabel=xlabel,
        target_time_per_measurement=target_time_per_measurement,
        max_time=max_time,
        equality_check=equality_check,
        show_progress=show_progress,
        logx=logx,
        logy=logy,
    )
    runner.start()


def live(  # noqa: PLR0913
    setup: Callable[[int], object],
    kernels: Sequence[Callable[..., object]],
    n_range: Sequence[int] | Sequence[np.ndarray] | np.ndarray,
    *,
    labels: list[str] | None = None,
    xlabel: str | None = None,
    target_time_per_measurement: float = 1.0,
    max_time: float | None = None,
    equality_check: (
        Callable[[object, object], bool | np.bool_] | None
    ) = default_equality_check,
    show_progress: bool = True,
    logx: Literal["auto"] | bool = "auto",
    logy: Literal["auto"] | bool = "auto",
) -> None:
    """Show live plot of the performance benchmark.

    Raises
    ------
    PerfplotValueError
        If inputs are invalid.

    """
    if labels is None:
        labels = [k.__name__ for k in kernels]

    n_range_arr = np.asarray(n_range)
    if len(n_range_arr.shape) != 1:
        msg = "n_range must be a 1D array-like object"
        raise PerfplotValueError(msg)
    n_range_list: list[np.ndarray] = [
        np.array(item) for item in cast(list[object], n_range_arr.tolist())
    ]

    if logx == "auto":
        if any(n <= 0 for n in n_range_list):
            logx = False
        else:
            log_n_range = cast(npt.NDArray[np.float64], np.log(n_range_list))
            diff = log_n_range - np.linspace(
                log_n_range[0], log_n_range[-1], len(log_n_range)
            )
            logx = bool(np.all(np.abs(diff) < LOG_TOLERANCE))

    if logy == "auto":
        logy = logx

    _live_plot_impl(
        setup=setup,
        kernels=kernels,
        n_range=n_range_list,
        labels=labels,
        xlabel=xlabel,
        target_time_per_measurement=target_time_per_measurement,
        max_time=max_time,
        equality_check=equality_check,
        show_progress=show_progress,
        logx=bool(logx),
        logy=bool(logy),
    )


def bench(  # noqa: PLR0913, C901
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    *,
    setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None = None,
    flops: Callable[[int], float] | None = None,
    labels: list[str] | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    target_time_per_measurement: float = 1.0,
    max_time: float | None = None,
    equality_check: (
        Callable[[object, object], bool | np.bool_] | None
    ) = default_equality_check,
    show_progress: bool = True,
) -> PerfplotData:
    """Run performance benchmark on specified kernels.

    Returns
    -------
    PerfplotData
        The resulting benchmark data container.

    """
    if labels is None:
        labels = [k.__name__ for k in kernels]

    timings_s = cast(
        npt.NDArray[np.float64],
        np.full((len(n_range), len(kernels)), np.nan),
    )
    cutoff_reached = cast(
        npt.NDArray[np.bool_],
        np.zeros(len(kernels), dtype=bool),
    )

    if flops is None:
        flop = None
    else:
        n_list = list(n_range)
        flop_list = [flops(int(n)) for n in n_list]
        flop = np.array(flop_list)

    task1 = None
    task2 = None

    with Progress() as progress:
        if show_progress:
            task1 = progress.add_task("Overall", total=len(n_range))
            task2 = progress.add_task("Kernels", total=len(kernels))

        def callback() -> None:
            if show_progress and task2 is not None:
                progress.update(task2, advance=1)

        b = Bench(
            setup,
            kernels,
            equality_check,
            n_range,
            target_time_per_measurement,
            max_time,
            labels,
            cutoff_reached,
            callback=callback,
        )

        for i in range(len(n_range)):
            try:
                timings_s[i] = next(b)
            except KeyboardInterrupt:
                timings_s = timings_s[:i]
                n_range = n_range[:i]
                break

            n_range = b.n_range

            if show_progress:
                if task1 is not None:
                    progress.update(task1, advance=1)
                if task2 is not None:
                    progress.reset(task2)

    return PerfplotData(n_range, timings_s.T, flop, labels, xlabel, title)


# For backward compatibility:
def plot(  # noqa: PLR0913
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    *,
    setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None = None,
    flops: Callable[[int], float] | None = None,
    labels: list[str] | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    target_time_per_measurement: float = 1.0,
    max_time: float | None = None,
    equality_check: (
        Callable[[object, object], bool | np.bool_] | None
    ) = default_equality_check,
    show_progress: bool = True,
    time_unit: str = "s",
    logx: Literal["auto"] | bool = "auto",
    logy: Literal["auto"] | bool = "auto",
    relative_to: int | None = None,
) -> None:
    """Plot the performance benchmark directly."""
    out = bench(
        kernels=kernels,
        n_range=n_range,
        setup=setup,
        flops=flops,
        labels=labels,
        xlabel=xlabel,
        title=title,
        target_time_per_measurement=target_time_per_measurement,
        max_time=max_time,
        equality_check=equality_check,
        show_progress=show_progress,
    )
    out.plot(
        time_unit=time_unit,
        logx=logx,
        logy=logy,
        relative_to=relative_to,
    )


def show(  # noqa: PLR0913
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    *,
    setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None = None,
    flops: Callable[[int], float] | None = None,
    labels: list[str] | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    target_time_per_measurement: float = 1.0,
    max_time: float | None = None,
    equality_check: (
        Callable[[object, object], bool | np.bool_] | None
    ) = default_equality_check,
    show_progress: bool = True,
    time_unit: str = "s",
    relative_to: int | None = None,
    logx: bool | Literal["auto"] = "auto",
    logy: bool | Literal["auto"] = "auto",
) -> None:
    """Show the performance benchmark plot directly."""
    out = bench(
        kernels=kernels,
        n_range=n_range,
        setup=setup,
        flops=flops,
        labels=labels,
        xlabel=xlabel,
        title=title,
        target_time_per_measurement=target_time_per_measurement,
        max_time=max_time,
        equality_check=equality_check,
        show_progress=show_progress,
    )
    out.show(
        time_unit=time_unit,
        relative_to=relative_to,
        logx=logx,
        logy=logy,
    )


def save(  # noqa: PLR0913
    filename: str | io.BytesIO,
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    *,
    setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None = None,
    flops: Callable[[int], float] | None = None,
    labels: list[str] | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    target_time_per_measurement: float = 1.0,
    max_time: float | None = None,
    equality_check: (
        Callable[[object, object], bool | np.bool_] | None
    ) = default_equality_check,
    show_progress: bool = True,
    transparent: bool = True,
    time_unit: str = "s",
    logx: bool | Literal["auto"] = "auto",
    logy: bool | Literal["auto"] = "auto",
    relative_to: int | None = None,
) -> None:
    """Save the performance benchmark plot to a file."""
    out = bench(
        kernels=kernels,
        n_range=n_range,
        setup=setup,
        flops=flops,
        labels=labels,
        xlabel=xlabel,
        title=title,
        target_time_per_measurement=target_time_per_measurement,
        max_time=max_time,
        equality_check=equality_check,
        show_progress=show_progress,
    )
    out.save(
        filename,
        transparent=transparent,
        time_unit=time_unit,
        logx=logx,
        logy=logy,
        relative_to=relative_to,
    )

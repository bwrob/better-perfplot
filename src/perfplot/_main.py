"""Performance plotting module for Python code snippets."""

from __future__ import annotations

import io
import time
import timeit
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast, final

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
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

# Type-safe wrappers to avoid basedpyright reportUnknownMemberType warnings
# on numpy/matplotlib
_np_allclose = cast("Callable[[object, object], bool]", np.allclose)
_np_any = cast("Callable[[object], bool]", np.any)
_np_all = cast("Callable[[object], bool]", np.all)
_np_min = cast("Callable[[object], float]", np.min)
_np_nanmin = cast("Callable[[object], float]", np.nanmin)
_np_nanmax = cast("Callable[[object], float]", np.nanmax)
_np_log = cast("Callable[[object], npt.NDArray[np.float64]]", np.log)
_np_linspace = cast(
    "Callable[[float, float, int], npt.NDArray[np.float64]]",
    np.linspace,
)
_np_abs = cast("Callable[[object], npt.NDArray[np.float64]]", np.abs)

_plt_loglog = cast("Callable[..., list[object]]", plt.loglog)
_plt_semilogx = cast("Callable[..., list[object]]", plt.semilogx)
_plt_semilogy = cast("Callable[..., list[object]]", plt.semilogy)
_plt_plot = cast("Callable[..., list[object]]", plt.plot)
_plt_title = cast("Callable[..., object]", plt.title)
_plt_xlabel = cast("Callable[..., object]", plt.xlabel)
_plt_gca = plt.gca
_plt_show = cast("Callable[..., None]", plt.show)
_plt_savefig = cast("Callable[..., None]", plt.savefig)
_plt_close = cast("Callable[..., None]", plt.close)
_plt_subplots = cast(
    "Callable[..., tuple[Figure, Axes]]",
    plt.subplots,
)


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

    return _np_allclose(a, b)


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

    def __init__(
        self,
        n_range: list[int] | list[np.ndarray] | np.ndarray,
        timings_s: npt.NDArray[np.float64],
        *args: object,
        **kwargs: object,
    ) -> None:
        """Initialize the PerfplotData object."""
        self.n_range = np.asarray(n_range)
        self.timings_s = timings_s

        args_iter = iter(args)
        flop = next(args_iter, kwargs.get("flop"))
        labels = next(args_iter, kwargs.get("labels"))
        xlabel = next(args_iter, kwargs.get("xlabel"))
        title = next(args_iter, kwargs.get("title"))

        self.flop = cast(npt.NDArray[np.float64] | None, flop)
        self.labels = cast(list[str], labels if labels is not None else [])
        self.xlabel = cast(str | None, xlabel)
        self.title = cast(str | None, title)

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
            if _np_any(self.n_range <= 0):
                logx_val = False
            else:
                log_n_range = _np_log(self.n_range)
                linlog = _np_linspace(
                    cast(float, log_n_range[0]),
                    cast(float, log_n_range[-1]),
                    len(log_n_range),
                )
                rel_diff = (log_n_range - linlog)[1:-1] / log_n_range[1:-1]
                logx_val = bool(_np_all(_np_abs(rel_diff) <= REL_DIFF_TOLERANCE))

        logy_val = logy
        if logy == "auto":
            logy_val = (
                False
                if relative_to is not None or self.flop is not None
                else bool(logx_val)
            )

        return bool(logx_val), bool(logy_val)

    @staticmethod
    def _get_plot_function(*, logx: bool, logy: bool) -> Callable[..., list[object]]:
        """Get the appropriate plotting function based on scales.

        Returns
        -------
        Callable
            The matplotlib plotting function.

        """
        if logx and logy:
            return _plt_loglog
        if logx:
            return _plt_semilogx
        if logy:
            return _plt_semilogy
        return _plt_plot

    def _plot_timings(
        self,
        plotfun: Callable[..., list[object]],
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
                time_unit = _auto_time_unit(_np_min(self.timings_s))
            elif time_unit not in si_time:
                msg = f"Provided `time_unit` '{time_unit}' is not valid"
                raise PerfplotValueError(msg)

            scaled_timings = self.timings_s / si_time[time_unit]
            ylabel = f"Runtime [{time_unit}]"
        else:
            scaled_timings = cast(
                "npt.NDArray[np.float64]",
                self.timings_s / self.timings_s[relative_to],
            )
            ylabel = f"Runtime\nrelative to {self.labels[relative_to]}"

        scaled_timings_list = cast("list[list[float]]", scaled_timings.tolist())
        for t, label in zip(scaled_timings_list, self.labels, strict=False):
            _ = plotfun(self.n_range, t, label=label)

        return ylabel

    def _plot_flops(
        self, plotfun: Callable[..., list[object]], relative_to: int | None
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
            _ = _plt_title("FLOPS")
        else:
            flops = cast(
                "npt.NDArray[np.float64]",
                self.timings_s[relative_to] / self.timings_s,
            )
            _ = _plt_title(f"FLOPS relative to {self.labels[relative_to]}")

        flops_list = cast("list[list[float]]", flops.tolist())
        for fl, label in zip(flops_list, self.labels, strict=False):
            _ = plotfun(self.n_range, fl, label=label)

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
            _ = matplotx.ylabel_top(ylabel)
        else:
            self._plot_flops(plotfun, relative_to)

        if self.xlabel:
            _ = _plt_xlabel(self.xlabel)
        if self.title:
            _ = _plt_title(self.title)
        if relative_to is not None and not logy_val:
            ax = _plt_gca()
            _ = ax.set_ylim(bottom=0.0)

        _ = matplotx.line_labels()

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
        _ = _plt_show()

    def save(
        self,
        filename: str | io.BytesIO,
        *,
        transparent: bool = True,
        bbox_inches: str = "tight",
        **kwargs: object,
    ) -> None:
        """Save the performance plot to a file."""
        time_unit = cast(str, kwargs.get("time_unit", "s"))
        relative_to = cast(int | None, kwargs.get("relative_to"))
        logx = cast(str | bool, kwargs.get("logx", "auto"))
        logy = cast(str | bool, kwargs.get("logy", "auto"))

        self.plot(
            time_unit=time_unit,
            relative_to=relative_to,
            logx=logx,
            logy=logy,
        )
        _ = _plt_savefig(filename, transparent=transparent, bbox_inches=bbox_inches)
        _ = _plt_close()


# Dynamically assign __repr__ to avoid reportImplicitOverride under Python 3.10
def _perfplot_data_repr(self: PerfplotData) -> str:
    table = Table(show_header=True)
    table.add_column("n")
    for label in self.labels:
        table.add_column(label)

    n_range_list = cast(list[object], self.n_range.tolist())
    timings_list = cast(
        "list[list[float]]",
        cast("npt.NDArray[np.float64]", self.timings_s.T).tolist(),
    )
    for n, t in zip(n_range_list, timings_list, strict=False):
        lst = [str(n)] + [str(tt) for tt in t]
        table.add_row(*lst)

    f = io.StringIO()
    console = Console(file=f)
    console.print(table)
    return f.getvalue()


PerfplotData.__repr__ = _perfplot_data_repr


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

    def __init__(
        self,
        setup: Callable[[int], object] | Sequence[Callable[[int], object]] | None,
        kernels: Sequence[Callable[..., object]],
        *args: object,
        **kwargs: object,
    ) -> None:
        """Initialize the Bench iterator.

        Raises
        ------
        PerfplotValueError
            If n_range shape is not 1D.

        """
        args_iter = iter(args)
        equality_check = next(args_iter, kwargs.get("equality_check"))
        n_range = next(args_iter, kwargs.get("n_range"))
        target_time_per_measurement = next(
            args_iter, kwargs.get("target_time_per_measurement", 1.0)
        )
        max_time = next(args_iter, kwargs.get("max_time"))
        labels = next(args_iter, kwargs.get("labels"))
        cutoff_reached = next(args_iter, kwargs.get("cutoff_reached"))
        callback = next(args_iter, kwargs.get("callback"))

        self.setup = setup
        self.kernels = kernels
        self.equality_check = cast(
            Callable[[object, object], bool | np.bool_] | None,
            equality_check,
        )

        if n_range is None:
            msg = "n_range is required"
            raise PerfplotValueError(msg)

        n_range_val = cast(list[int] | list[np.ndarray] | np.ndarray, n_range)
        if len(np.asarray(n_range_val).shape) != 1:
            msg = "n_range must be a 1D array-like object"
            raise PerfplotValueError(msg)

        self.n_range = [
            np.array(item)
            for item in cast(list[object], np.asarray(n_range_val).tolist())
        ]
        self.target_time_per_measurement = cast(float, target_time_per_measurement)
        self.max_time = cast(float | None, max_time)
        self.labels = cast(list[str], labels if labels is not None else [])
        self.cutoff_reached = cast(npt.NDArray[np.bool_], cutoff_reached)
        self.callback = cast(Callable[[], None] | None, callback)

        self.idx = 0

    def __iter__(self) -> Bench:
        """Return the iterator object.

        Returns
        -------
        Bench
            The iterator itself.

        """
        return self

    def _raise_equality_error(self, reference: object, val: object, k: int) -> None:
        msg = (
            "Equality check failure.\n"
            f"{self.labels[0]}:\n"
            f"{reference}:\n\n"
            f"{self.labels[k]}:\n"
            f"{val}:\n"
        )
        raise PerfplotError(msg)

    def _eval_equality(self, r: object, v: object) -> bool | np.bool_:
        if not self.equality_check:
            return True
        try:
            return self.equality_check(r, v)
        except TypeError as err:
            msg = "Error in equality_check. Try setting equality_check=None."
            raise PerfplotError(msg) from err

    def _check_tuple_equality(
        self, reference: tuple[object, ...], val: object, k: int
    ) -> None:
        if not isinstance(val, tuple):
            self._raise_equality_error(reference, val, k)
            return
        val_tuple = cast("tuple[object, ...]", val)
        if len(reference) != len(val_tuple):
            self._raise_equality_error(reference, val_tuple, k)
        for r, v in zip(reference, val_tuple, strict=False):
            if not self._eval_equality(r, v):
                self._raise_equality_error(reference, val_tuple, k)

    def _check_equality(self, reference: object, val: object, k: int) -> None:
        """Verify that the value matches the reference object using equality_check."""
        if not self.equality_check:
            return
        if isinstance(reference, tuple):
            self._check_tuple_equality(
                cast("tuple[object, ...]", reference), val, k
            )
        elif not self._eval_equality(reference, val):
            self._raise_equality_error(reference, val, k)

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

    def _get_setup_data(
        self, k: int, n: int, default_data: tuple[object, ...]
    ) -> tuple[object, ...]:
        if isinstance(self.setup, list):
            setup_list = cast("list[Callable[[int], object]]", self.setup)
            setup_res = setup_list[k](n)
            return (
                cast(tuple[object, ...], setup_res)
                if isinstance(setup_res, tuple)
                else (setup_res,)
            )
        return default_data

    def _run_repeated_measurement(
        self,
        data: tuple[object, ...],
        kernel: Callable[..., object],
        t_ns: float,
    ) -> float:
        remaining_time_ns = int(self.target_time_per_measurement / si_time["ns"])
        remaining_time_ns -= int(t_ns)
        repeat = remaining_time_ns // int(t_ns)
        if repeat > 0:
            t2 = _b(data, kernel, repeat)
            return min(t_ns, t2)
        return t_ns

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

        data = self._get_setup_data(k, n, data)
        t_ns, val = self._measure_kernel(kernel, data)

        if k == 0:
            reference = val
        else:
            self._check_equality(reference, val, k)

        if self.max_time is not None and t_ns * si_time["ns"] > self.max_time:
            self.cutoff_reached[k] = True

        t_ns = self._run_repeated_measurement(data, kernel, t_ns)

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
            data = (
                cast(tuple[object, ...], setup_res)
                if isinstance(setup_res, tuple)
                else (setup_res,)
            )

        reference = None
        timings: list[float] = []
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
        min_timing_ns = float(_np_min(tm))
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
    return float(_np_min(tm))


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

    def __init__(
        self,
        *,
        setup: Callable[[int], object],
        kernels: Sequence[Callable[..., object]],
        **kwargs: object,
    ) -> None:
        """Initialize the LivePlotRunner."""
        self.setup = setup
        self.kernels = kernels
        self.n_range = cast(list[np.ndarray], kwargs["n_range"])
        self.labels = cast(list[str], kwargs["labels"])
        self.xlabel = cast(str | None, kwargs.get("xlabel"))
        self.target_time_per_measurement = cast(
            float, kwargs.get("target_time_per_measurement", 1.0)
        )
        self.max_time = cast(float | None, kwargs.get("max_time"))
        self.equality_check = cast(
            Callable[[object, object], bool | np.bool_] | None,
            kwargs.get("equality_check"),
        )
        self.show_progress = cast(bool, kwargs.get("show_progress", True))
        self.logx = cast(bool, kwargs.get("logx", False))
        self.logy = cast(bool, kwargs.get("logy", False))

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
            cast("Callable[[object, object], None]", line.set_data)(self.xdata, yd)
        return self.lines

    def run(self, data: np.ndarray) -> list[Line2D]:
        """Update animation data for each step.

        Returns
        -------
        list[Line2D]
            The updated matplotlib lines.

        """
        data_list = cast("list[float]", data.tolist())
        for t, yd in zip(data_list, self.ydata, strict=False):
            yd.append(t)

        self.xdata = self.n_range[: len(self.ydata[0])]

        if len(self.xdata) > 1:
            ax = _plt_gca()
            _ = ax.set_xlim(
                float(_np_nanmin(self.xdata)), float(_np_nanmax(self.xdata))
            )

        yd = np.asarray(self.ydata)
        if yd.size > 1:
            ax = _plt_gca()
            _ = ax.set_ylim(float(_np_nanmin(yd)), float(_np_nanmax(yd)))

        cast(
            "Callable[[], None]",
            _plt_gca().figure.canvas.draw,
        )()

        for line, yd in zip(self.lines, self.ydata, strict=False):
            cast("Callable[[object, object], None]", line.set_data)(self.xdata, yd)

        if self.show_progress and self.task1 is not None and self.task2 is not None:
            self.progress.update(self.task1, advance=1)
            self.progress.reset(self.task2)
        return self.lines

    def callback(self) -> None:
        """Update kernel progress."""
        if self.show_progress and self.task2 is not None:
            self.progress.update(self.task2, advance=1)

    def _determine_plot_function(self, ax: Axes) -> Callable[..., list[Line2D]]:
        if self.logx and self.logy:
            return cast("Callable[..., list[Line2D]]", ax.loglog)
        if self.logx:
            return cast("Callable[..., list[Line2D]]", ax.semilogx)
        if self.logy:
            return cast("Callable[..., list[Line2D]]", ax.semilogy)
        return cast("Callable[..., list[Line2D]]", ax.plot)

    def start(self) -> None:
        """Start the live animation."""
        with self.progress as progress:
            if self.show_progress:
                self.task1 = progress.add_task("Overall", total=len(self.n_range))
                self.task2 = progress.add_task("Kernels", total=len(self.kernels))

            fig, ax = _plt_subplots()
            plotfun = self._determine_plot_function(ax)

            self.lines = [plotfun([], [], label=label)[0] for label in self.labels]

            _ = cast("Callable[..., object]", ax.legend)()
            _ = matplotx.ylabel_top("Runtime [s]")
            if self.xlabel:
                _ = cast("Callable[..., object]", ax.set_xlabel)(self.xlabel)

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

            _ = _plt_show()


def _live_plot_impl(
    *,
    setup: Callable[[int], object],
    kernels: Sequence[Callable[..., object]],
    **kwargs: object,
) -> None:
    """Run the live animation plot (internal implementation)."""
    runner = LivePlotRunner(
        setup=setup,
        kernels=kernels,
        **kwargs,
    )
    runner.start()


def live(
    setup: Callable[[int], object],
    kernels: Sequence[Callable[..., object]],
    n_range: Sequence[int] | Sequence[np.ndarray] | np.ndarray,
    **kwargs: object,
) -> None:
    """Show a live animation plot of the performance benchmark.

    Parameters
    ----------
    setup : Callable
        A function preparing the input data for a given size n.
    kernels : Sequence[Callable]
        A sequence of functions to benchmark.
    n_range : Sequence or np.ndarray
        The range of input sizes to benchmark.
    **kwargs : object
        Optional keyword arguments:
        labels : list of str, optional
            The labels for the kernels in the plot.
        xlabel : str, optional
            Label for the x-axis.
        target_time_per_measurement : float, default: 1.0
            Target execution time per measurement in seconds.
        max_time : float, optional
            Maximum execution time allowed for benchmarking.
        equality_check : Callable, optional
            A function to check the outputs of the kernels.
        show_progress : bool, default: True
            Whether to display progress bars.
        logx : bool or str, default: "auto"
            Whether to use log scale for the x-axis.
        logy : bool or str, default: "auto"
            Whether to use log scale for the y-axis.

    Raises
    ------
    PerfplotValueError
        If the inputs are invalid.

    """
    labels = cast(list[str] | None, kwargs.get("labels"))
    xlabel = cast(str | None, kwargs.get("xlabel"))
    target_time_per_measurement = cast(
        float, kwargs.get("target_time_per_measurement", 1.0)
    )
    max_time = cast(float | None, kwargs.get("max_time"))
    equality_check = cast(
        Callable[[object, object], bool | np.bool_] | None,
        kwargs.get("equality_check", default_equality_check),
    )
    show_progress = cast(bool, kwargs.get("show_progress", True))
    logx = cast(str | bool, kwargs.get("logx", "auto"))
    logy = cast(str | bool, kwargs.get("logy", "auto"))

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
        if any(_np_min(n) <= 0 for n in n_range_list):
            logx = False
        else:
            log_n_range = _np_log(n_range_list)
            diff = log_n_range - _np_linspace(
                cast(float, log_n_range[0]),
                cast(float, log_n_range[-1]),
                len(log_n_range),
            )
            logx = bool(_np_all(_np_abs(diff) < LOG_TOLERANCE))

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


def _compute_flop(
    flops: Callable[[int], float] | None,
    n_range: list[int] | list[np.ndarray] | np.ndarray,
) -> npt.NDArray[np.float64] | None:
    if flops is None:
        return None
    return np.array([flops(int(n)) for n in list(n_range)])


def _update_progress(
    progress: Progress,
    *,
    show_progress: bool,
    task1: TaskID | None,
    task2: TaskID | None,
) -> None:
    if show_progress:
        if task1 is not None:
            progress.update(task1, advance=1)
        if task2 is not None:
            progress.reset(task2)


def _run_bench_loop(
    b: Bench,
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    timings_s: npt.NDArray[np.float64],
    progress_info: tuple[Progress, bool, TaskID | None, TaskID | None],
) -> tuple[list[int] | list[np.ndarray] | np.ndarray, npt.NDArray[np.float64]]:
    progress, show_progress, task1, task2 = progress_info
    for i in range(len(n_range)):
        try:
            timings_s[i] = next(b)
        except KeyboardInterrupt:
            timings_s = timings_s[:i]
            n_range = n_range[:i]
            break

        n_range = b.n_range
        _update_progress(
            progress,
            show_progress=show_progress,
            task1=task1,
            task2=task2,
        )
    return n_range, timings_s


def bench(
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    **kwargs: object,
) -> PerfplotData:
    """Run performance benchmark on specified kernels.

    Parameters
    ----------
    kernels : Sequence[Callable]
        A sequence of functions to benchmark.
    n_range : list or np.ndarray
        The range of input sizes to benchmark.
    **kwargs : object
        Optional keyword arguments:
        setup : Callable or list of Callables, optional
            Function(s) preparing data for a given size n.
        labels : list of str, optional
            The labels for the kernels.
        equality_check : Callable, optional
            Function to check the outputs of the kernels.
        target_time_per_measurement : float, default: 1.0
            Target execution time per measurement in seconds.
        max_time : float, optional
            Maximum execution time allowed.
        flops : Callable, optional
            Function returning FLOPS for a given size n.
        show_progress : bool, default: True
            Whether to display progress bars.
        xlabel : str, optional
            Label for the x-axis.
        title : str, optional
            Title for the plot.

    Returns
    -------
    PerfplotData
        The resulting benchmark data container.

    """
    labels = cast(list[str] | None, kwargs.get("labels"))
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

    flop = _compute_flop(
        cast(Callable[[int], float] | None, kwargs.get("flops")), n_range
    )
    show_progress = cast(bool, kwargs.get("show_progress", True))
    tasks: list[TaskID | None] = [None, None]

    with Progress() as progress:
        if show_progress:
            tasks[0] = progress.add_task("Overall", total=len(n_range))
            tasks[1] = progress.add_task("Kernels", total=len(kernels))

        def callback() -> None:
            if show_progress and tasks[1] is not None:
                progress.update(tasks[1], advance=1)

        b = Bench(
            cast(
                Callable[[int], object]
                | Sequence[Callable[[int], object]]
                | None,
                kwargs.get("setup"),
            ),
            kernels,
            cast(
                Callable[[object, object], bool | np.bool_] | None,
                kwargs.get("equality_check", default_equality_check),
            ),
            n_range,
            cast(float, kwargs.get("target_time_per_measurement", 1.0)),
            cast(float | None, kwargs.get("max_time")),
            labels,
            cutoff_reached,
            callback,
        )

        n_range, timings_s = _run_bench_loop(
            b, n_range, timings_s, (progress, show_progress, tasks[0], tasks[1])
        )

    return PerfplotData(
        n_range,
        cast("npt.NDArray[np.float64]", timings_s.T),
        flop,
        labels,
        cast(str | None, kwargs.get("xlabel")),
        cast(str | None, kwargs.get("title")),
    )


# For backward compatibility:
def plot(
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    **kwargs: object,
) -> None:
    """Plot the performance benchmark directly.

    Parameters
    ----------
    kernels : Sequence[Callable]
        A sequence of functions to benchmark.
    n_range : list or np.ndarray
        The range of input sizes to benchmark.
    **kwargs : object
        Optional keyword arguments:
        time_unit : str, default: "s"
            The SI time unit for the y-axis ("s", "ms", "us", "ns").
        logx : bool or str, default: "auto"
            Whether to use log scale for the x-axis.
        logy : bool or str, default: "auto"
            Whether to use log scale for the y-axis.
        relative_to : int, optional
            The index of the kernel to plot relative to.
        setup : Callable or list of Callables, optional
            Function(s) preparing data for a given size n.
        labels : list of str, optional
            The labels for the kernels.
        equality_check : Callable, optional
            Function to check the outputs of the kernels.
        target_time_per_measurement : float, default: 1.0
            Target execution time per measurement in seconds.
        max_time : float, optional
            Maximum execution time allowed.
        flops : Callable, optional
            Function returning FLOPS for a given size n.
        show_progress : bool, default: True
            Whether to display progress bars.
        xlabel : str, optional
            Label for the x-axis.
        title : str, optional
            Title for the plot.

    """
    time_unit = cast(str, kwargs.pop("time_unit", "s"))
    logx = cast(str | bool, kwargs.pop("logx", "auto"))
    logy = cast(str | bool, kwargs.pop("logy", "auto"))
    relative_to = cast(int | None, kwargs.pop("relative_to", None))

    out = bench(kernels=kernels, n_range=n_range, **kwargs)
    out.plot(
        time_unit=time_unit,
        logx=logx,
        logy=logy,
        relative_to=relative_to,
    )


def show(
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    **kwargs: object,
) -> None:
    """Show the performance benchmark plot directly.

    Parameters
    ----------
    kernels : Sequence[Callable]
        A sequence of functions to benchmark.
    n_range : list or np.ndarray
        The range of input sizes to benchmark.
    **kwargs : object
        Optional keyword arguments:
        time_unit : str, default: "s"
            The SI time unit for the y-axis ("s", "ms", "us", "ns").
        logx : bool or str, default: "auto"
            Whether to use log scale for the x-axis.
        logy : bool or str, default: "auto"
            Whether to use log scale for the y-axis.
        relative_to : int, optional
            The index of the kernel to plot relative to.
        setup : Callable or list of Callables, optional
            Function(s) preparing data for a given size n.
        labels : list of str, optional
            The labels for the kernels.
        equality_check : Callable, optional
            Function to check the outputs of the kernels.
        target_time_per_measurement : float, default: 1.0
            Target execution time per measurement in seconds.
        max_time : float, optional
            Maximum execution time allowed.
        flops : Callable, optional
            Function returning FLOPS for a given size n.
        show_progress : bool, default: True
            Whether to display progress bars.
        xlabel : str, optional
            Label for the x-axis.
        title : str, optional
            Title for the plot.

    """
    time_unit = cast(str, kwargs.pop("time_unit", "s"))
    relative_to = cast(int | None, kwargs.pop("relative_to", None))
    logx = cast(str | bool, kwargs.pop("logx", "auto"))
    logy = cast(str | bool, kwargs.pop("logy", "auto"))

    out = bench(kernels=kernels, n_range=n_range, **kwargs)
    out.show(
        time_unit=time_unit,
        relative_to=relative_to,
        logx=logx,
        logy=logy,
    )


def save(
    filename: str | io.BytesIO,
    kernels: Sequence[Callable[..., object]],
    n_range: list[int] | list[np.ndarray] | np.ndarray,
    **kwargs: object,
) -> None:
    """Save the performance benchmark plot to a file.

    Parameters
    ----------
    filename : str or io.BytesIO
        The target path or byte stream to save to.
    kernels : Sequence[Callable]
        A sequence of functions to benchmark.
    n_range : list or np.ndarray
        The range of input sizes to benchmark.
    **kwargs : object
        Optional keyword arguments:
        transparent : bool, default: True
            Whether the background of the saved plot is transparent.
        time_unit : str, default: "s"
            The SI time unit for the y-axis ("s", "ms", "us", "ns").
        logx : bool or str, default: "auto"
            Whether to use log scale for the x-axis.
        logy : bool or str, default: "auto"
            Whether to use log scale for the y-axis.
        relative_to : int, optional
            The index of the kernel to plot relative to.
        setup : Callable or list of Callables, optional
            Function(s) preparing data for a given size n.
        labels : list of str, optional
            The labels for the kernels.
        equality_check : Callable, optional
            Function to check the outputs of the kernels.
        target_time_per_measurement : float, default: 1.0
            Target execution time per measurement in seconds.
        max_time : float, optional
            Maximum execution time allowed.
        flops : Callable, optional
            Function returning FLOPS for a given size n.
        show_progress : bool, default: True
            Whether to display progress bars.
        xlabel : str, optional
            Label for the x-axis.
        title : str, optional
            Title for the plot.

    """
    transparent = cast(bool, kwargs.pop("transparent", True))
    time_unit = cast(str, kwargs.pop("time_unit", "s"))
    logx = cast(str | bool, kwargs.pop("logx", "auto"))
    logy = cast(str | bool, kwargs.pop("logy", "auto"))
    relative_to = cast(int | None, kwargs.pop("relative_to", None))

    out = bench(kernels=kernels, n_range=n_range, **kwargs)
    out.save(
        filename,
        transparent=transparent,
        time_unit=time_unit,
        logx=logx,
        logy=logy,
        relative_to=relative_to,
    )

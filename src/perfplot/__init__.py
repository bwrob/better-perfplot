# pyright: reportUnknownVariableType=false
"""Performance plots for Python code snippets."""

from .__about__ import __version__
from ._main import bench, live, plot, save, show

__all__ = ["__version__", "bench", "live", "plot", "save", "show"]

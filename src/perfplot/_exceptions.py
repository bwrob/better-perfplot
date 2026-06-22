"""Custom exception classes for the perfplot package."""


class PerfplotError(Exception):
    """Base exception class for all perfplot exceptions."""


class PerfplotValueError(ValueError):
    """ValueError subclass representing invalid values passed to perfplot."""


class PerfplotRuntimeError(RuntimeError):
    """RuntimeError subclass representing errors during benchmark execution."""

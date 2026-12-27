"""Interface to SAD: run scripts and read their results."""

from .runner import SadError, SadResult, find_sad, run_sad, select_line

__all__ = ["SadError", "SadResult", "find_sad", "run_sad", "select_line"]

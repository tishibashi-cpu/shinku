"""Check the radiation in a SAD build by running it on small invented lattices.

The SAD version number is not used: builds from different branches number
their versions differently, and fixes are not tied to versions. Each check
runs SAD and compares its behaviour with the analytic answer.
"""

from .checks import CHECKS, CheckResult, Status, run_checks
from .notes import USAGE_NOTES

__all__ = ["CHECKS", "CheckResult", "Status", "USAGE_NOTES", "run_checks"]

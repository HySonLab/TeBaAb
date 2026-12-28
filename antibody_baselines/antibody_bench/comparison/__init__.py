"""Harvest, metrics, figures and the compiled report.

Named `comparison`, not `compare`, so it cannot shadow `antibody_bench.compare()`
- Python binds a subpackage as an attribute of its parent on import.
"""
from . import figures, harvest, metrics, report  # noqa: F401

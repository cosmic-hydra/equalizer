"""One module per paper, each a runnable evaluation task.

Every task carries a `Citation`, a prompt, a deterministic grader and the
aggregation its paper reports. `registry.py` is the only place that decides
which of these are public.
"""

from .base import Task  # noqa: F401

__all__ = ["Task"]

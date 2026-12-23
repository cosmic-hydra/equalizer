"""Equalizer — a research-grade frontier evaluation harness.

Equalizer is the evaluation harness for Parasource. It exists to make one
thing hard to fake: the number a model is credited with.

Every task in this package is a re-implementation of a published paper's
*method*, carrying its citation, its metric definition, and its grader. The
shipped data are deliberately small fixtures so the harness runs offline and
deterministically; a fixture score validates the machinery, never a model.
"""

__version__ = "0.1.0"

from .types import Example, Prediction, Score, TaskResult, Request, Citation  # noqa: F401

__all__ = [
    "__version__",
    "Example",
    "Prediction",
    "Score",
    "TaskResult",
    "Request",
    "Citation",
]

"""The task registry.

Registering a task is a claim that it implements a paper. The registry refuses
a task with no citation, because an uncited benchmark is a number with no
definition behind it.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .tasks.base import Task
from .tasks.cot import ChainOfThoughtTask
from .tasks.lost_in_the_middle import LostInTheMiddleTask
from .tasks.passk import PassAtKTask
from .tasks.react import ReactTask
from .tasks.self_consistency import SelfConsistencyTask
from .tasks.self_refine import SelfRefineTask

_CLASSES = (
    ChainOfThoughtTask,
    SelfConsistencyTask,
    PassAtKTask,
    LostInTheMiddleTask,
    SelfRefineTask,
    ReactTask,
)


def all_tasks() -> List[Task]:
    tasks = [cls() for cls in _CLASSES]
    for task in tasks:
        if task.paper is None:
            raise ValueError("task %r has no citation and cannot be registered" % (task.name,))
        if not task.name:
            raise ValueError("task %r has no name" % (type(task).__name__,))
    return tasks


def by_name() -> Dict[str, Task]:
    return {t.name: t for t in all_tasks()}


def resolve(names: Sequence[str]) -> List[Task]:
    """Resolve task names, preserving the order given. Unknown names are an error."""
    table = by_name()
    if not names or list(names) == ["all"]:
        return [table[k] for k in sorted(table)]
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError("unknown task(s): %s; available: %s" % (", ".join(missing), ", ".join(sorted(table))))
    return [table[n] for n in names]

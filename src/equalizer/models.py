"""Model adapters.

An adapter is small on purpose: it turns a ``Request`` into a list of strings
and nothing else. Every scoring decision lives in a task, never here, so a
model cannot influence how it is graded.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .types import Request


class ModelError(RuntimeError):
    """Raised when an adapter cannot produce samples."""


class FixtureModel:
    """Deterministic adapter that replays recorded outputs.

    This is the default model, and its honesty matters: it does not answer
    questions, it replays a table. ``equalizer run`` with ``--model fixture``
    proves the harness, the graders and the statistics work end to end. It says
    nothing about any model's capability, and every report it produces is
    stamped ``fixture`` to stop the number travelling as if it were a result.

    A table key is ``(task, condition, example_id)``. ``condition`` is ``""``
    for tasks that have only one prompt; papers that compare conditions (chain
    of thought versus standard, refine round r) key on it.
    """

    name = "fixture"
    is_fixture = True

    def __init__(self, table: Mapping[Sequence[str], Sequence[str]], name: Optional[str] = None):
        if name:
            self.name = name
        self._table: Dict[Tuple[str, str, str], List[str]] = {}
        for key, outputs in table.items():
            parts = list(key)
            if len(parts) == 2:
                parts = [parts[0], "", parts[1]]
            if len(parts) != 3:
                raise ValueError("fixture key must be (task, condition, id) or (task, id): %r" % (key,))
            self._table[(str(parts[0]), str(parts[1]), str(parts[2]))] = list(outputs)
        self.calls = 0

    def generate(self, request: Request) -> List[str]:
        key = (
            str(request.meta.get("task", "")),
            str(request.meta.get("condition", "")),
            str(request.meta.get("example_id", "")),
        )
        self.calls += 1
        if key not in self._table:
            raise ModelError(
                "fixture has no recorded output for %r; add it to the task fixture "
                "table rather than letting the harness invent one" % (key,)
            )
        outputs = self._table[key]
        if not outputs:
            raise ModelError("fixture for %r is empty" % (key,))
        n = max(1, request.n)
        return [outputs[i % len(outputs)] for i in range(n)]


class OpenAICompatibleModel:
    """Adapter for any ``/v1/chat/completions`` endpoint.

    Reads the key from the environment at call time, never stores it, and never
    writes it into a report or a manifest. Any provider that speaks the OpenAI
    chat schema works: pass ``--endpoint`` and ``--model``.
    """

    is_fixture = False

    def __init__(
        self,
        model: str,
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        api_key_env: str = "EQUALIZER_API_KEY",
        api_key_file: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.name = model
        self.endpoint = endpoint
        self.api_key_env = api_key_env
        self.api_key_file = api_key_file
        self.timeout = timeout

    def _api_key(self) -> Optional[str]:
        """Environment first, then a key file. Never written to a report."""
        key = os.environ.get(self.api_key_env)
        if key:
            return key.strip()
        if self.api_key_file:
            try:
                with open(self.api_key_file, "r", encoding="utf-8") as fh:
                    return fh.read().strip() or None
            except OSError:
                return None
        return None

    def generate(self, request: Request) -> List[str]:
        key = self._api_key()
        if not key:
            raise ModelError(
                "no credential for model %r: set %s or pass --api-key-file; "
                "the fixture adapter is the offline default"
                % (self.name, self.api_key_env)
            )
        payload = {
            "model": self.name,
            "messages": [{"role": "user", "content": request.prompt}],
            "n": max(1, request.n),
            "temperature": request.temperature,
        }
        if request.stop:
            payload["stop"] = list(request.stop)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer %s" % key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - network path
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise ModelError("HTTP %s from %s: %s" % (exc.code, self.endpoint, detail))
        except urllib.error.URLError as exc:  # pragma: no cover - network path
            raise ModelError("cannot reach %s: %s" % (self.endpoint, exc.reason))
        choices = data.get("choices") or []
        if not choices:
            raise ModelError("endpoint returned no choices: %r" % (data,))
        return [c.get("message", {}).get("content", "") for c in choices]

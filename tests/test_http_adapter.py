"""The HTTP adapter, against a real local server speaking the chat schema.

Everything else in the suite stops at the adapter boundary. This test crosses
it: a socket, JSON in both directions, HTTP status handling, `n` choices, the
retry path and the cache. No credential and no network beyond localhost.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from equaliser.cache import ResponseCache
from equaliser.execution import InstrumentedModel
from equaliser.models import ModelError, OpenAICompatibleModel
from equaliser.types import Request


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence the server
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.seen.append({"body": body, "authorization": self.headers.get("Authorization")})

        state = self.server
        if state.fail_first > 0:
            state.fail_first -= 1
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"transient"}')
            return

        n = body.get("n", 1)
        payload = {
            "choices": [
                {"message": {"role": "assistant", "content": "4" if i == 0 else "5"}} for i in range(n)
            ]
        }
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.seen = []
    httpd.fail_first = 0
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


def _adapter(server, key="test-key"):
    port = server.server_address[1]
    endpoint = "http://127.0.0.1:%d/v1/chat/completions" % port
    return OpenAICompatibleModel(
        model="deepseek/deepseek-v4.1-flash-1214",
        endpoint=endpoint,
        api_key_env="EQUALISER_TEST_KEY",
        api_key_file=None,
    ), endpoint


def _request(n=1):
    return Request(prompt="What is 2+2?", n=n, meta={"task": "t", "condition": "", "example_id": "e"})


def test_generates_over_http(monkeypatch, server):
    monkeypatch.setenv("EQUALISER_TEST_KEY", "test-key")
    adapter, _ = _adapter(server)
    assert adapter.generate(_request()) == ["4"]
    seen = server.seen[0]
    assert seen["body"]["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert seen["body"]["messages"][0]["content"] == "What is 2+2?"
    assert seen["authorization"] == "Bearer test-key"


def test_returns_n_choices(monkeypatch, server):
    monkeypatch.setenv("EQUALISER_TEST_KEY", "test-key")
    adapter, _ = _adapter(server)
    assert adapter.generate(_request(n=2)) == ["4", "5"]


def test_missing_credential_fails_before_the_network(monkeypatch, server):
    monkeypatch.delenv("EQUALISER_TEST_KEY", raising=False)
    adapter, _ = _adapter(server)
    with pytest.raises(ModelError) as exc:
        adapter.generate(_request())
    assert "credential" in str(exc.value)
    assert server.seen == []


def test_key_file_is_read(monkeypatch, server, tmp_path):
    monkeypatch.delenv("EQUALISER_TEST_KEY", raising=False)
    keyfile = tmp_path / "key"
    keyfile.write_text("file-key\n", encoding="utf-8")
    adapter, _ = _adapter(server)
    adapter.api_key_file = str(keyfile)
    adapter.generate(_request())
    assert server.seen[0]["authorization"] == "Bearer file-key"


def test_http_error_becomes_model_error(monkeypatch, server):
    monkeypatch.setenv("EQUALISER_TEST_KEY", "test-key")
    server.fail_first = 1
    adapter, _ = _adapter(server)
    with pytest.raises(ModelError) as exc:
        adapter.generate(_request())
    assert "HTTP 500" in str(exc.value)


def test_retry_recovers_and_cache_prevents_a_second_call(monkeypatch, server, tmp_path):
    monkeypatch.setenv("EQUALISER_TEST_KEY", "test-key")
    server.fail_first = 2
    adapter, _ = _adapter(server)
    model = InstrumentedModel(
        adapter,
        cache=ResponseCache(str(tmp_path)),
        retries=3,
        retry_base_seconds=0.0,
    )
    assert model.generate(_request()) == ["4"]
    assert model.stats.retries == 2
    calls_after_success = len(server.seen)

    # Second identical call: served from cache, no new HTTP request.
    assert model.generate(_request()) == ["4"]
    assert len(server.seen) == calls_after_success
    assert model.stats.cache_hits == 1


def test_provider_presets_resolve_endpoint_and_key_variable():
    from equaliser.cli import PROVIDERS, _resolve_endpoint, _resolve_key_env

    class Args:
        endpoint = None
        api_key_env = None
        provider = "mistral"

    assert _resolve_endpoint(Args()) == PROVIDERS["mistral"][0]
    assert _resolve_key_env(Args()) == "MISTRAL_API_KEY"
    assert "api.mistral.ai" in PROVIDERS["mistral"][0]
    assert "openrouter.ai" in PROVIDERS["openrouter"][0]


def test_explicit_endpoint_overrides_provider():
    from equaliser.cli import _resolve_endpoint

    class Args:
        endpoint = "http://localhost:1234/v1/chat/completions"
        api_key_env = None
        provider = "mistral"

    assert _resolve_endpoint(Args()) == "http://localhost:1234/v1/chat/completions"

#!/usr/bin/env python3
"""A stub Perplexity Agent API for Equalizer's integration tests.

Speaks the documented surface: POST with a JSON body (model, instructions,
input, tools, max_steps), responses with an `output` array (`function_call`
items, `message` items) and a `usage` object. Behavior comes from a script
file: a JSON array of responses, served in order; when the script runs out,
every request is answered with a plain message.

Each request body is appended to $STUB_LOG as one NDJSON line, so tests can
assert on exactly what the driver sent. GET any path answers 200, which is
what `equalizer doctor` probes.

Env:
  STUB_LOG     NDJSON log of request bodies
  STUB_SCRIPT  path to a JSON array of scripted responses
  STUB_READY   file to write "READY <port>" once listening
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = os.environ["STUB_LOG"]
SCRIPT_PATH = os.environ["STUB_SCRIPT"]
READY = os.environ["STUB_READY"]

with open(SCRIPT_PATH) as f:
    script = json.load(f)

state = {"next": 0}


def next_response():
    index = state["next"]
    state["next"] += 1
    if index < len(script):
        return script[index]
    # Default: a plain answer, so a test that under-scripts still terminates.
    return {
        "id": f"resp_default_{index}",
        "output": [
            {
                "id": f"msg_default_{index}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "stub default answer", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "cost": {"total_cost": 0.0001}},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, body):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self._reply(200, {"ok": True})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"unparseable": raw.decode("utf-8", "replace")}
        with open(LOG, "a") as f:
            f.write(json.dumps(body) + "\n")

        response = next_response()
        status = response.pop("status", 200)
        if status != 200:
            message = response.get("error", "stub refusal")
            self._reply(status, {"error": {"message": message, "type": "stub", "code": status}})
            return
        self._reply(200, response)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 0), Handler)
    with open(READY, "w") as f:
        f.write(f"READY {server.server_address[1]}\n")
    server.serve_forever()

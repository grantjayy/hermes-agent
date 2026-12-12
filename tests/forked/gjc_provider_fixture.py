# FORK-FILE harnesses
"""Loopback OpenAI-compatible model provider; only the external model boundary is faked.

Markers in the last user message select deterministic behaviour so tests can
correlate exact submissions with exact results and count provider requests:

- ``[[probe:REF]]``          -> final text ``FINAL_TEXT<tag:REF>``
- ``[[ask:REF|opt1|opt2]]``  -> one ``ask`` tool call; the follow-up request that
                                carries the tool result answers ``ANSWERED<tag:REF:<result>>``
- ``[[hold:NAME]]``          -> the response is withheld until ``release(NAME)``;
                                keeps the GJC turn in flight for steer/cancel tests
- ``[[large]]``              -> 20,000 two-byte characters, beyond the SDK result bound
- ``[[error:REF]]``          -> HTTP 500 with a JSON error body (provider failure)
- ``[[malformed:REF]]``      -> HTTP 200 event stream whose data line is not JSON

Every request also records the ``model`` it asked for, so a test can prove which
configured profile reached this boundary.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARKER = re.compile(r"\[\[(probe|ask|hold|large|error|malformed)(?::([^\]]*))?\]\]")
HOLD_LIMIT_SECONDS = 120.0


@dataclass(frozen=True, slots=True)
class ProviderCall:
    method: str
    path: str
    marker: str | None
    tool_result: str | None
    model: str | None
    at: float


def _record(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return {str(key): item for key, item in value.items()}


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        item = _record(part)
        text = item.get("text")
        if item.get("type") == "text" and isinstance(text, str):
            parts.append(text)
    return "".join(parts)


class FakeProvider:
    """Threaded loopback server; ``calls`` records every request in arrival order."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls: list[ProviderCall] = []
        self.model_ids: set[str] = set()
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._arrived = threading.Condition(self._lock)
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/fixture/release/"):
                    provider.release(self.path.rsplit("/", 1)[1])
                    self._json({"released": True})
                    return
                provider._record("GET", self.path, None, None, None)
                ids = sorted(provider.model_ids) or ["model"]
                self._json({"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body: object = json.loads(self.rfile.read(length) or b"{}")
                messages = body.get("messages") if isinstance(body, dict) else None
                if not isinstance(messages, list):
                    raise ValueError("fixture provider requires a messages list")
                model = body.get("model") if isinstance(body, dict) else None
                provider._respond(self, messages, model if isinstance(model, str) else None)

            def _json(self, value: object) -> None:
                payload = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._started = False

    @property
    def url(self) -> str:
        return "http://127.0.0.1:" + str(self._server.server_address[1]) + "/"

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def stop(self) -> None:
        """Release held responses and close the listener; safe before ``start``.

        ``shutdown`` waits for ``serve_forever`` to acknowledge, so it must only
        run once the loop is live or a failed-setup teardown would block forever.
        """
        with self._lock:
            for event in self._events.values():
                event.set()
        if self._started:
            self._server.shutdown()
            self._thread.join(timeout=10)
        self._server.server_close()

    def release(self, name: str) -> None:
        self._event(name).set()

    def wait_for_call(self, marker: str, count: int = 1, timeout: float = 60.0) -> None:
        """Block until ``count`` POST requests carrying ``marker`` have arrived."""
        with self._arrived:
            if not self._arrived.wait_for(
                lambda: sum(1 for c in self.calls if c.marker == marker) >= count, timeout
            ):
                raise TimeoutError("fixture provider never received " + marker)

    def count(self, marker: str | None) -> int:
        with self._lock:
            return sum(1 for c in self.calls if c.method == "POST" and c.marker == marker)

    def total(self) -> int:
        """Every model request so far, whatever its marker."""
        with self._lock:
            return sum(1 for c in self.calls if c.method == "POST")

    def models(self, marker: str) -> set[str]:
        """Model ids requested for ``marker``; the profile oracle at the model boundary."""
        with self._lock:
            return {c.model for c in self.calls if c.marker == marker and c.model is not None}

    @staticmethod
    def model_id(profile: str) -> str:
        return "model-" + profile

    def models_config(self, profiles: tuple[str, ...]) -> str:
        """``models.yml`` binding each GJC profile to its own model id on this provider.

        Distinct ids per profile make the chosen profile observable in the request
        the provider receives; the provider answers every id the same way.
        """
        lines = [
            "providers:",
            "  fixture:",
            "    baseUrl: " + self.url + "v1",
            "    api: openai-completions",
            "    auth: none",
            "    models:",
        ]
        for profile in profiles:
            self.model_ids.add(self.model_id(profile))
            lines.extend([
                "      - id: " + self.model_id(profile),
                "        name: fixture " + profile,
                "        contextWindow: 32768",
            ])
        lines.append("profiles:")
        for profile in profiles:
            lines.extend([
                "  " + profile + ":",
                "    required_providers: [fixture]",
                "    model_mapping:",
                "      default: fixture/" + self.model_id(profile),
            ])
        return "\n".join(lines) + "\n"

    def _event(self, name: str) -> threading.Event:
        with self._lock:
            return self._events.setdefault(name, threading.Event())

    def _record(
        self, method: str, path: str, marker: str | None, tool_result: str | None, model: str | None
    ) -> None:
        with self._arrived:
            self.calls.append(ProviderCall(method, path, marker, tool_result, model, time.time()))
            self._arrived.notify_all()

    def _respond(self, handler: BaseHTTPRequestHandler, messages: list[object], model: str | None) -> None:
        rows = [_record(message) for message in messages]
        last = rows[-1] if rows else {}
        users = [row for row in rows if row.get("role") == "user"]
        user_text = _message_text(users[-1].get("content")) if users else ""
        found = MARKER.search(user_text)
        kind = found.group(1) if found else None
        argument = found.group(2) or "" if found else ""
        marker = kind + ":" + argument if kind else None
        tool_result = _message_text(last.get("content")) if last.get("role") == "tool" else None
        self._record("POST", handler.path, marker, tool_result, model)
        if kind == "error":
            payload = json.dumps({"error": {"message": "fixture provider failure " + argument, "type": "server_error"}}).encode()
            handler.send_response(500)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
            return
        if kind == "malformed":
            self._stream(handler, [b"data: {this is not json " + argument.encode() + b"\n\n"])
            return
        if tool_result is not None:
            if argument.startswith("held-continuation|"):
                self._event("after-input").wait(HOLD_LIMIT_SECONDS)
            answer = "ANSWERED<" + self.tag + ":" + argument + ":" + tool_result.replace("\n", " ") + ">"
            self._stream_text(handler, answer)
            return
        if kind == "ask":
            reference, *labels = argument.split("|")
            question: dict[str, object] = {
                "id": "fixture_" + reference,
                "question": "Fixture question " + reference,
                "options": [{"label": label} for label in labels],
            }
            if reference == "multi-controls":
                question["multi"] = True
            self._stream_tool_call(handler, "call_" + reference, "ask", {"questions": [question]})
            return
        if kind == "hold":
            self._event(argument).wait(HOLD_LIMIT_SECONDS)
            self._stream_text(handler, "HELD<" + self.tag + ":" + argument + ">")
            return
        if kind == "large":
            self._stream_text(handler, "é" * 20000)
            return
        self._stream_text(handler, "FINAL_TEXT<" + self.tag + ":" + (argument or "unmarked") + ">")

    @staticmethod
    def _chunk(delta: dict[str, object], finish: str | None) -> bytes:
        return (
            "data: "
            + json.dumps({
                "id": "fixture",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            })
            + "\n\n"
        ).encode()

    def _stream(self, handler: BaseHTTPRequestHandler, chunks: list[bytes]) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for chunk in chunks:
            handler.wfile.write(chunk)
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()

    def _stream_text(self, handler: BaseHTTPRequestHandler, text: str) -> None:
        self._stream(handler, [self._chunk({"role": "assistant", "content": text}, None), self._chunk({}, "stop")])

    def _stream_tool_call(
        self, handler: BaseHTTPRequestHandler, call_id: str, name: str, arguments: dict[str, object]
    ) -> None:
        call = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        self._stream(
            handler,
            [
                self._chunk({"role": "assistant", "content": None, "tool_calls": [call]}, None),
                self._chunk({}, "tool_calls"),
            ],
        )

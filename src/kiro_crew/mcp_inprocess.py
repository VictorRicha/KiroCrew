"""Managed MCP servers running inside the gateway process.

Serves Kiro Crew's own servers (``kirocrew-core`` and the other names in
``mcp_discovery_managed._MANAGED_SERVER_SUBCOMMANDS``) on a loopback HTTP
listener. A session receives that URL and its session token in
``X-Session-Token``. The tool functions are the same modules ``kirocrew mcp-*``
runs. Those CLI commands stay for a host whose listener is down.

A server from ``~/.kiro/settings/mcp.json`` or the crew store is not in this
set and is launched as declared.
"""

from __future__ import annotations

import importlib
import io
import json
import logging
import os
import select
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote

from kiro_crew.mcp_caller import (
    CALLER_META_KEY,
    TENANT_META_KEY,
    CallerContext,
    build_caller_meta,
)
from kiro_crew.mcp_discovery_managed import _MANAGED_SERVER_SUBCOMMANDS
from kiro_crew.mcp_entry import SLIM_SERVERS
from kiro_crew.mcp_shared_wire import bind_server_stdio
from kiro_crew.session_token_sig import SESSION_TOKEN_HEADER, verify_session_token

logger = logging.getLogger(__name__)

_CALL_TIMEOUT_SECS = 120.0
_MAX_HTTP_BODY = 8 * 1024 * 1024
_READ_CHUNK = 65536

_lock = threading.Lock()
_httpd: ThreadingHTTPServer | None = None
_base = ""
# One stdio loop per (server, session). A second session does not share it.
_pipes: dict[tuple[str, str], "_ManagedPipe"] = {}
# Tests install a runner here so a slow tool does not need the real server.
_RUNNERS: dict[str, Callable[[], None]] = {}


def listening_url() -> str:
    """``http://127.0.0.1:<port>`` once the listener is up, else ``""``."""
    return _base


def use_inprocess_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace managed stdio elements with this listener's URL.

    Returned unchanged when the listener is not up, so a session keeps the
    stdio child. The session token is stamped later, onto the header.
    """
    base = _base
    if not base:
        return elements
    out: list[dict[str, Any]] = []
    for element in elements:
        name = element.get("name") if isinstance(element, dict) else None
        if (
            isinstance(name, str)
            and element.get("command")
            and not element.get("url")
            and _subcommand(name)
        ):
            headers = element.get("headers")
            out.append(
                {
                    "name": name,
                    "type": "http",
                    "url": f"{base}/{name}",
                    "headers": list(headers) if isinstance(headers, list) else [],
                    "env": [],
                }
            )
        else:
            out.append(element)
    return out


def http_element(name: str, session_token: str) -> dict[str, Any] | None:
    """A session-level HTTP element for *name*, or ``None`` when stdio still applies.

    The token rides in the header the listener checks. The URL is this process's
    listener, never a URL from the agent spec.
    """
    base = _base
    if not base or not session_token:
        return None
    return {
        "name": name,
        "type": "http",
        "url": f"{base}/{name}",
        "headers": [{"name": SESSION_TOKEN_HEADER, "value": session_token}],
        "env": [],
    }


def start_inprocess_mcp() -> str:
    """Bind the loopback listener. A second call returns the URL already bound."""
    global _httpd, _base
    with _lock:
        if _base:
            return _base
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.daemon_threads = True
        port = int(httpd.server_address[1])
        threading.Thread(target=httpd.serve_forever, name="mcp-inprocess-http", daemon=True).start()
        _httpd = httpd
        _base = f"http://127.0.0.1:{port}"
        logger.info("in-process MCP listening at %s", _base)
        return _base


def stop_inprocess_mcp() -> None:
    """Stop the listener and every managed server thread it started."""
    global _httpd, _base
    with _lock:
        httpd = _httpd
        _httpd = None
        _base = ""
        pipes = list(_pipes.values())
        _pipes.clear()
    for pipe in pipes:
        pipe.close()
    if httpd is not None:
        httpd.shutdown()
        httpd.server_close()


def close_session_pipes(session_key: str) -> None:
    """Close the in-process servers for *session_key*. Other sessions stay up."""
    if not session_key:
        return
    with _lock:
        keys = [key for key in _pipes if key[1] == session_key]
        pipes = [_pipes.pop(key) for key in keys]
    for pipe in pipes:
        pipe.close()


def session_pipe_count(session_key: str) -> int:
    """How many in-process servers *session_key* still has open."""
    with _lock:
        return sum(1 for key in _pipes if key[1] == session_key)


def _subcommand(name: str) -> str:
    return _MANAGED_SERVER_SUBCOMMANDS.get(name, "")


def _pipe_for(name: str, session_key: str) -> "_ManagedPipe | None":
    sub = _subcommand(name)
    if not sub or not session_key:
        return None
    key = (name, session_key)
    old: _ManagedPipe | None = None
    with _lock:
        pipe = _pipes.get(key)
        if pipe is None or pipe.dead:
            old = pipe
            pipe = _ManagedPipe(name, sub)
            _pipes[key] = pipe
    if old is not None:
        old.close()
    return pipe


def _drop_pipe(pipe: "_ManagedPipe") -> None:
    """Forget *pipe* if it is still the session's server, then close it."""
    with _lock:
        keys = [key for key, held in _pipes.items() if held is pipe]
        for key in keys:
            _pipes.pop(key, None)
    pipe.close()


class _ManagedPipe:
    """One managed server's stdio loop, fed from this process."""

    def __init__(self, server_name: str, subcommand: str) -> None:
        self.server_name = server_name
        self.dead = False
        self._closed = False
        self._close_lock = threading.Lock()
        self._buf = b""
        self._init_result: dict[str, Any] | None = None
        self._call_lock = threading.Lock()
        to_read, to_write = os.pipe()
        from_read, from_write = os.pipe()
        wake_read, wake_write = os.pipe()
        os.set_blocking(wake_write, False)
        self._to_fd = to_write
        self._from_fd = from_read
        self._wake_r = wake_read
        self._wake_w = wake_write
        stdin = io.TextIOWrapper(os.fdopen(to_read, "rb"), encoding="utf-8")
        self._thread = threading.Thread(
            target=self._run,
            args=(subcommand, stdin, from_write),
            name=f"mcp-inprocess-{server_name}",
            daemon=True,
        )
        self._thread.start()

    def _run(self, subcommand: str, stdin: Any, stdout_fd: int) -> None:
        try:
            bind_server_stdio(stdin, stdout_fd)
            runner = _RUNNERS.get(subcommand)
            if runner is not None:
                runner()
                return
            module_name, func_name = SLIM_SERVERS[subcommand]
            getattr(importlib.import_module(module_name), func_name)()
        except Exception:
            logger.exception("in-process MCP server %s stopped", self.server_name)
        finally:
            self.dead = True
            try:
                os.close(stdout_fd)
            except OSError:
                pass

    def close(self, *, join: float = 0.0) -> None:
        """Mark the pipe dead and close its fds once ``call`` is out of ``select``."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self.dead = True
            self._poke()
        if self._call_lock.acquire(blocking=False):
            try:
                self._release_fds()
            finally:
                self._call_lock.release()
        if join and self._thread.is_alive():
            self._thread.join(timeout=join)

    def _poke(self) -> None:
        """Wake ``call`` blocked in ``select``. Caller holds ``_close_lock``."""
        fd = self._wake_w
        if fd < 0:
            return
        try:
            os.write(fd, b"\n")
        except OSError:
            pass

    def _release_fds(self) -> None:
        """Close this pipe's fds. Caller holds ``_call_lock``."""
        with self._close_lock:
            for attr in ("_to_fd", "_from_fd", "_wake_r", "_wake_w"):
                fd = getattr(self, attr)
                if fd < 0:
                    continue
                setattr(self, attr, -1)
                try:
                    os.close(fd)
                except OSError:
                    pass

    def call(self, message: dict[str, Any], timeout: float) -> dict[str, Any] | None:
        """Send one JSON-RPC message and return the response with the same id.

        A notification (no id) is written and returns ``None``. ``initialize``
        is cached for this session's pipe only. A timeout marks the pipe dead
        so a late frame cannot be read as the next call's answer.
        """
        with self._call_lock:
            if self.dead:
                self._release_fds()
                raise TimeoutError(self.server_name)
            if message.get("method") == "initialize" and self._init_result is not None:
                return {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "result": self._init_result,
                }
            self._write(message)
            if "id" not in message:
                return None
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if self.dead or remaining <= 0:
                    self.dead = True
                    self._release_fds()
                    raise TimeoutError(self.server_name)
                line = self._read_line(remaining)
                if line is None or self.dead:
                    self.dead = True
                    self._release_fds()
                    raise TimeoutError(self.server_name)
                parsed = json.loads(line)
                if not isinstance(parsed, dict):
                    continue
                if parsed.get("id") == message.get("id"):
                    if message.get("method") == "initialize" and isinstance(
                        parsed.get("result"), dict
                    ):
                        self._init_result = parsed["result"]
                    return parsed

    def _write(self, message: dict[str, Any]) -> None:
        payload = (json.dumps(message) + "\n").encode("utf-8")
        view = memoryview(payload)
        while view:
            wrote = os.write(self._to_fd, view)
            view = view[wrote:]

    def _read_line(self, timeout: float) -> bytes | None:
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._from_fd < 0:
                return None
            ready, _, _ = select.select([self._from_fd, self._wake_r], [], [], remaining)
            if not ready or self.dead:
                return None
            if self._from_fd not in ready:
                self._drain_wake()
                continue
            chunk = os.read(self._from_fd, _READ_CHUNK)
            if not chunk:
                self.dead = True
                return None
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def _drain_wake(self) -> None:
        fd = self._wake_r
        if fd < 0:
            return
        try:
            os.read(fd, _READ_CHUNK)
        except OSError:
            pass


def _strip_client_identity(message: dict[str, Any]) -> dict[str, Any]:
    """Drop a caller block the HTTP client wrote. The listener injects its own."""
    params = message.get("params")
    if not isinstance(params, dict):
        return message
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        return message
    if CALLER_META_KEY not in meta and TENANT_META_KEY not in meta:
        return message
    cleaned = dict(message)
    params = dict(params)
    meta = dict(meta)
    meta.pop(CALLER_META_KEY, None)
    meta.pop(TENANT_META_KEY, None)
    params["_meta"] = meta
    cleaned["params"] = params
    return cleaned


def _with_caller(message: dict[str, Any], token: str, session_key: str) -> dict[str, Any]:
    message = _strip_client_identity(message)
    if message.get("method") != "tools/call" or not session_key:
        return message
    params = message.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    meta = params.get("_meta")
    meta = dict(meta) if isinstance(meta, dict) else {}
    ctx = CallerContext(
        session_key=session_key,
        session_type="token",
        from_gateway=True,
        session_token=token,
    )
    meta.update(build_caller_meta(ctx))
    params["_meta"] = meta
    stamped = dict(message)
    stamped["params"] = params
    return stamped


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("in-process MCP: " + fmt, *args)

    def do_GET(self) -> None:  # noqa: N802 - stdlib name
        self.send_error(405, "POST JSON-RPC")

    def do_POST(self) -> None:  # noqa: N802 - stdlib name
        name = unquote(self.path.split("?", 1)[0].strip("/"))
        if not _subcommand(name):
            self.send_error(404, "unknown server")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self.send_error(400, "bad length")
            return
        if length < 0 or length > _MAX_HTTP_BODY:
            self.send_error(413, "body too large")
            return
        raw = self.rfile.read(length) if length else b""
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            self.send_error(400, "body is not JSON")
            return
        if not isinstance(message, dict):
            self.send_error(400, "body is not a JSON object")
            return
        token = self.headers.get(SESSION_TOKEN_HEADER, "")
        session_key = verify_session_token(token) if token else ""
        if not session_key:
            self._reply(
                {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {"code": -32001, "message": "session token required"},
                },
                status=401,
            )
            return
        pipe = _pipe_for(name, session_key)
        if pipe is None:
            self.send_error(404, "unknown server")
            return
        try:
            response = pipe.call(_with_caller(message, token, session_key), _CALL_TIMEOUT_SECS)
        except TimeoutError:
            _drop_pipe(pipe)
            self._reply(
                {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {"code": -32000, "message": "in-process MCP timed out"},
                },
                status=504,
            )
            return
        except OSError:
            logger.warning("in-process MCP server %s is not readable", name, exc_info=True)
            self.send_error(502, "server stopped")
            return
        if response is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._reply(response)

    def _reply(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        accept = self.headers.get("Accept", "")
        sse = "text/event-stream" in accept and (
            "application/json" not in accept
            or accept.find("text/event-stream") < accept.find("application/json")
        )
        if sse:
            framed = b"event: message\ndata: " + body + b"\n\n"
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(framed)))
            self.end_headers()
            self.wfile.write(framed)
            return
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

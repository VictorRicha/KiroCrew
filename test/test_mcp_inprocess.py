"""Managed MCP tools answered in this process, not by a ``kirocrew mcp-*`` child."""

from __future__ import annotations

import http.client
import json
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from kiro_crew.mcp_inprocess import (
    close_session_pipes,
    http_element,
    listening_url,
    session_pipe_count,
    start_inprocess_mcp,
    stop_inprocess_mcp,
    use_inprocess_elements,
)
from kiro_crew.session_token_sig import SESSION_TOKEN_HEADER


def _post(base: str, server: str, message: dict, token: str = "") -> tuple[int, dict]:
    body = json.dumps(message).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers[SESSION_TOKEN_HEADER] = token
    request = urllib.request.Request(f"{base}/{server}", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = exc.code
    return status, json.loads(raw.decode("utf-8"))


@pytest.fixture
def inprocess_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path))
    base = start_inprocess_mcp()
    try:
        yield base
    finally:
        stop_inprocess_mcp()


def _token_for(monkeypatch, mapping: dict[str, str]) -> None:
    monkeypatch.setattr(
        "kiro_crew.mcp_inprocess.verify_session_token",
        lambda presented: mapping.get(presented, ""),
    )


def test_core_tools_list_runs_without_spawning_mcp_core(inprocess_mcp, monkeypatch):
    def _refuse_child(*_args, **_kwargs):
        raise AssertionError("managed MCP spawned a child")

    monkeypatch.setattr(subprocess, "Popen", _refuse_child)
    _token_for(monkeypatch, {"list-token": "dashboard:list"})
    status, init = _post(
        inprocess_mcp,
        "kirocrew-core",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        "list-token",
    )
    assert status == 200
    assert init["result"]["serverInfo"]["name"] == "kirocrew-core"
    status, listed = _post(
        inprocess_mcp,
        "kirocrew-core",
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        "list-token",
    )
    assert status == 200
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert "learn_list" in names
    assert "browser" in names


def test_tools_call_requires_a_session_token(inprocess_mcp):
    status, body = _post(
        inprocess_mcp,
        "kirocrew-core",
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "learn_list", "arguments": {}},
        },
    )
    assert status == 401
    assert body["error"]["code"] == -32001


def test_learn_list_answers_in_process(inprocess_mcp, monkeypatch):
    token = "inprocess-test-token"
    _token_for(monkeypatch, {token: "dashboard:inprocess-test"})
    status, called = _post(
        inprocess_mcp,
        "kirocrew-core",
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "learn_list", "arguments": {}},
        },
        token,
    )
    assert status == 200
    text = called["result"]["content"][0]["text"]
    assert isinstance(text, str)
    assert text


def test_unknown_server_is_not_served(inprocess_mcp):
    request = urllib.request.Request(
        f"{inprocess_mcp}/some-user-server",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=5)
    assert caught.value.code == 404


def test_session_element_points_at_the_listener(inprocess_mcp):
    element = http_element("kirocrew-core", "session-token")
    assert element is not None
    assert element["url"] == f"{listening_url()}/kirocrew-core"
    assert element["headers"] == [{"name": SESSION_TOKEN_HEADER, "value": "session-token"}]
    assert "command" not in element
    rewritten = use_inprocess_elements(
        [{"name": "kirocrew-core", "command": "/opt/kc", "args": ["mcp-core"], "env": []}]
    )
    assert rewritten[0]["url"] == element["url"]
    assert "command" not in rewritten[0]
    left = use_inprocess_elements(
        [{"name": "my-github", "command": "npx", "args": ["server"], "env": []}]
    )
    assert left[0]["command"] == "npx"


_SLOW = threading.Event()
_RELEASE = threading.Event()


def run_isolated_server() -> None:
    """A one-tool server whose ``slow`` call waits until the test releases it."""
    from kiro_crew.mcp_shared import run_mcp_stdio_loop

    def _tools() -> list[dict]:
        return [
            {
                "name": "echo",
                "description": "echo",
                "inputSchema": {"type": "object", "properties": {"who": {"type": "string"}}},
            }
        ]

    def _call(_name: str, args: dict) -> str:
        who = args.get("who") if isinstance(args, dict) else ""
        if who == "slow":
            _SLOW.set()
            if not _RELEASE.wait(5):
                return "slow-timed-out"
            return "slow-result"
        return f"fast-{who}"

    run_mcp_stdio_loop("kirocrew-core", "0", _tools, _call)


def test_a_slow_call_does_not_block_another_session(inprocess_mcp, monkeypatch):
    _SLOW.clear()
    _RELEASE.clear()
    from kiro_crew import mcp_inprocess

    monkeypatch.setitem(mcp_inprocess._RUNNERS, "mcp-core", run_isolated_server)
    _token_for(monkeypatch, {"tok-slow": "dashboard:slow", "tok-fast": "dashboard:fast"})

    def _call(token: str, who: str, box: list) -> None:
        status, body = _post(
            inprocess_mcp,
            "kirocrew-core",
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"who": who}},
            },
            token,
        )
        box.append((status, body))

    slow_box: list = []
    fast_box: list = []
    slow = threading.Thread(target=_call, args=("tok-slow", "slow", slow_box))
    fast = threading.Thread(target=_call, args=("tok-fast", "fast", fast_box))
    slow.start()
    assert _SLOW.wait(5)
    fast.start()
    fast.join(2)
    assert not fast.is_alive()
    assert fast_box[0][0] == 200
    assert fast_box[0][1]["result"]["content"][0]["text"] == "fast-fast"
    assert slow.is_alive()
    _RELEASE.set()
    slow.join(5)
    assert slow_box[0][0] == 200
    assert slow_box[0][1]["result"]["content"][0]["text"] == "slow-result"


def test_closing_a_session_closes_only_its_pipes(inprocess_mcp, monkeypatch):
    _token_for(monkeypatch, {"tok-a": "dashboard:a", "tok-b": "dashboard:b"})
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    assert _post(inprocess_mcp, "kirocrew-core", message, "tok-a")[0] == 200
    assert _post(inprocess_mcp, "kirocrew-cron", message, "tok-a")[0] == 200
    assert _post(inprocess_mcp, "kirocrew-core", message, "tok-b")[0] == 200
    assert session_pipe_count("dashboard:a") == 2
    assert session_pipe_count("dashboard:b") == 1
    close_session_pipes("dashboard:a")
    assert session_pipe_count("dashboard:a") == 0
    assert session_pipe_count("dashboard:b") == 1
    stop_inprocess_mcp()
    assert session_pipe_count("dashboard:b") == 0


def test_stdio_launch_when_the_listener_is_down():
    assert listening_url() == ""
    assert http_element("kirocrew-core", "session-token") is None
    elements = [{"name": "kirocrew-core", "command": "/opt/kc", "args": ["mcp-core"]}]
    assert use_inprocess_elements(elements) == elements


def test_a_non_numeric_content_length_is_rejected(inprocess_mcp):
    parsed = urllib.parse.urlparse(inprocess_mcp)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    conn.request(
        "POST",
        "/kirocrew-core",
        body=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "nope"},
    )
    response = conn.getresponse()
    try:
        assert response.status == 400
    finally:
        response.read()
        conn.close()


def test_a_timed_out_call_is_not_the_next_answer(inprocess_mcp, monkeypatch):
    _SLOW.clear()
    _RELEASE.clear()
    from kiro_crew import mcp_inprocess

    monkeypatch.setitem(mcp_inprocess._RUNNERS, "mcp-core", run_isolated_server)
    monkeypatch.setattr(mcp_inprocess, "_CALL_TIMEOUT_SECS", 1.0)
    _token_for(monkeypatch, {"tok": "dashboard:one"})
    call = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "echo", "arguments": {"who": "slow"}},
    }
    status, body = _post(inprocess_mcp, "kirocrew-core", call, "tok")
    assert status == 504
    assert body["error"]["code"] == -32000
    monkeypatch.setattr(mcp_inprocess, "_CALL_TIMEOUT_SECS", 30.0)
    _RELEASE.set()
    call["params"]["arguments"]["who"] = "fast"
    status, body = _post(inprocess_mcp, "kirocrew-core", call, "tok")
    assert status == 200
    assert body["result"]["content"][0]["text"] == "fast-fast"
    assert session_pipe_count("dashboard:one") == 1


def test_rebinding_a_session_closes_only_the_old_pipes(inprocess_mcp, monkeypatch):
    _token_for(monkeypatch, {"tok-old": "dashboard:old", "tok-other": "dashboard:other"})
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    assert _post(inprocess_mcp, "kirocrew-core", message, "tok-old")[0] == 200
    assert _post(inprocess_mcp, "kirocrew-core", message, "tok-other")[0] == 200
    from kiro_crew.acp.session_handle_lifecycle import bind_session_key

    class _Handle:
        _session_key = ""
        _runtime = object()

    handle = _Handle()
    bind_session_key(handle, "dashboard:old")  # type: ignore[arg-type]
    assert session_pipe_count("dashboard:old") == 1
    assert handle._session_key == "dashboard:old"
    bind_session_key(handle, "dashboard:new")  # type: ignore[arg-type]
    assert session_pipe_count("dashboard:old") == 0
    assert session_pipe_count("dashboard:other") == 1
    assert handle._session_key == "dashboard:new"


def test_a_client_caller_block_is_replaced():
    from kiro_crew.mcp_caller import CALLER_META_KEY
    from kiro_crew.mcp_inprocess import _with_caller

    stamped = _with_caller(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "learn_list",
                "arguments": {},
                "_meta": {CALLER_META_KEY: {"sessionKey": "forged"}},
            },
        },
        "tok",
        "dashboard:real",
    )
    caller = stamped["params"]["_meta"][CALLER_META_KEY]
    assert caller["sessionKey"] == "dashboard:real"
    assert "forged" not in json.dumps(stamped)

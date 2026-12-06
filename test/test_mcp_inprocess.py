"""Managed MCP tools answered in this process, not by a ``kirocrew mcp-*`` child."""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request

import pytest

from kiro_crew.mcp_inprocess import (
    http_element,
    listening_url,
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


def test_core_tools_list_runs_without_spawning_mcp_core(inprocess_mcp, monkeypatch):
    def _refuse_child(*_args, **_kwargs):
        raise AssertionError("managed MCP spawned a child")

    monkeypatch.setattr(subprocess, "Popen", _refuse_child)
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
    )
    assert status == 200
    assert init["result"]["serverInfo"]["name"] == "kirocrew-core"
    status, listed = _post(
        inprocess_mcp,
        "kirocrew-core",
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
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
    monkeypatch.setattr(
        "kiro_crew.mcp_inprocess.verify_session_token",
        lambda presented: "dashboard:inprocess-test" if presented == token else "",
    )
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


def test_stdio_launch_when_the_listener_is_down():
    assert listening_url() == ""
    assert http_element("kirocrew-core", "session-token") is None
    elements = [{"name": "kirocrew-core", "command": "/opt/kc", "args": ["mcp-core"]}]
    assert use_inprocess_elements(elements) == elements

"""Direct offline tests for the portable MCP client and transports."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from novakit.mcp.client import McpClient, ToolCallResult
from novakit.mcp.transport import (
    HttpTransport,
    McpError,
    StdioTransport,
    create_transport,
)


@pytest.fixture
def mcp_server_path(tmp_path: Path) -> Path:
    script = tmp_path / "mcp_server.py"
    script.write_text(
        textwrap.dedent(
            """\
            import json, sys
            for line in sys.stdin:
                msg = json.loads(line)
                rid = msg.get("id")
                method = msg.get("method")
                params = msg.get("params", {})
                if method == "initialize":
                    result = {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "test-server"}}
                elif method == "tools/list":
                    result = {"tools": [{"name": "echo", "inputSchema": {}}]}
                elif method == "tools/call" and params.get("name") == "echo":
                    result = {"content": [{"type": "text", "text": params.get("arguments", {}).get("text", "")}]}
                else:
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Unknown"}}) + "\\n")
                    sys.stdout.flush()
                    continue
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\\n")
                sys.stdout.flush()
            """
        ),
        encoding="utf-8",
    )
    return script


@pytest.mark.asyncio
async def test_stdio_round_trip_and_client_flow(mcp_server_path: Path) -> None:
    transport = StdioTransport(sys.executable, [str(mcp_server_path)], {"EXTRA": "1"})
    client = McpClient(
        "server",
        transport,
        client_name="host",
        client_version="9.0",
    )
    try:
        await transport.connect()
        result = await client.initialize()
        assert result["serverInfo"]["name"] == "test-server"
        assert client.is_initialized is True
        assert (await client.list_tools())[0]["name"] == "echo"
        assert await client.call_tool("echo", {"text": "hello"}) == "hello"
        with pytest.raises(McpError) as error:
            await transport.send_request("unknown")
        assert error.value.code == -32601
        await transport.send_notification("notifications/initialized")
    finally:
        await client.close()
        await client.close()
    assert client.is_initialized is False


def test_stdio_requires_connection() -> None:
    transport = StdioTransport("missing")
    with pytest.raises(RuntimeError, match="not connected"):
        transport._stdin()
    with pytest.raises(RuntimeError, match="not connected"):
        transport._stdout()


@pytest.mark.asyncio
async def test_stdio_reader_skips_bad_lines_and_unknown_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = StdioTransport("missing")
    pending: asyncio.Future = asyncio.get_running_loop().create_future()

    class Lines:
        def __init__(self) -> None:
            self.items = iter(
                [
                    b"not json\n",
                    json.dumps({"id": "1", "result": {"ok": True}}).encode() + b"\n",
                    json.dumps({"id": "unknown", "result": {}}).encode() + b"\n",
                    json.dumps({"method": "notifications/progress"}).encode() + b"\n",
                    b"",
                ]
            )

        async def readline(self) -> bytes:
            return next(self.items)

    transport._pending["1"] = pending
    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()
    assert await pending == {"id": "1", "result": {"ok": True}}


@pytest.mark.asyncio
async def test_stdio_stderr_reader_drains_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = StdioTransport("missing")

    class Stderr:
        def __init__(self) -> None:
            self.items = iter([b"warning\n", b""])

        async def readline(self) -> bytes:
            return next(self.items)

    process = SimpleNamespace(stderr=Stderr())
    monkeypatch.setattr(transport, "_process", process)
    transport._start_stderr_reader()
    assert transport._stderr_task is not None
    await transport._stderr_task


@pytest.mark.asyncio
async def test_stdio_close_kills_process_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = StdioTransport("missing")

    class Process:
        returncode = None
        terminated = False
        killed = False

        def terminate(self) -> None:
            self.terminated = True

        async def wait(self) -> int:
            if not self.killed:
                raise TimeoutError
            self.returncode = 0
            return 0

        def kill(self) -> None:
            self.killed = True

    process = Process()
    monkeypatch.setattr(transport, "_process", process)
    await transport.close()
    assert process.terminated is True
    assert process.killed is True


@pytest.mark.asyncio
async def test_http_transport_requests_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = AsyncMock()
    response.__aenter__.return_value.json = AsyncMock(
        return_value={"id": "1", "result": {"ok": True}}
    )
    response.__aenter__.return_value.read = AsyncMock(return_value=b"")
    session = MagicMock()
    session.post.return_value = response
    session.close = AsyncMock()
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **_kwargs: session)

    transport = HttpTransport("https://example.test/mcp", {"X-Test": "1"}, timeout=5)
    with pytest.raises(RuntimeError, match="not connected"):
        transport._client()
    await transport.connect()
    assert await transport.send_request("ping", {"a": 1}) == {"ok": True}
    await transport.send_notification("notifications/initialized")
    await transport.close()
    session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_http_transport_error_response() -> None:
    response = AsyncMock()
    response.__aenter__.return_value.json = AsyncMock(
        return_value={"error": {"code": -1, "message": "bad"}}
    )
    session = MagicMock()
    session.post.return_value = response
    transport = HttpTransport("https://example.test/mcp")
    transport._session = session
    with pytest.raises(McpError, match="bad"):
        await transport.send_request("ping")


def test_create_transport_variants() -> None:
    assert isinstance(create_transport({"command": "python"}), StdioTransport)
    assert isinstance(create_transport({"url": "https://example.test"}), HttpTransport)
    with pytest.raises(ValueError, match="either 'command' or 'url'"):
        create_transport({})


@pytest.fixture
def mock_transport() -> AsyncMock:
    transport = AsyncMock()
    transport.send_request = AsyncMock()
    transport.send_notification = AsyncMock()
    transport.close = AsyncMock()
    return transport


@pytest.mark.asyncio
async def test_client_initialize_uses_injected_identity(
    mock_transport: AsyncMock,
) -> None:
    mock_transport.send_request.return_value = {
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "server"},
    }
    client = McpClient(
        "name",
        mock_transport,
        client_name="product",
        client_version="1.2.3",
    )
    await client.initialize()
    mock_transport.send_request.assert_awaited_once_with(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "product", "version": "1.2.3"},
        },
    )
    mock_transport.send_notification.assert_awaited_once_with(
        "notifications/initialized"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "text", "text": "hello"}], "hello"),
        ([{"type": "resource", "resource": {"text": "file"}}], "file"),
        (
            [{"type": "resource", "resource": {"uri": "img", "mimeType": "image/png"}}],
            "[Image: img]",
        ),
        ([{"type": "image", "mimeType": "image/png"}], "[Image: image/png data]"),
        ([{"type": "unknown"}], "{'type': 'unknown'}"),
    ],
)
async def test_client_formats_content(
    mock_transport: AsyncMock, content: list[dict], expected: str
) -> None:
    mock_transport.send_request.return_value = {"content": content}
    client = McpClient("name", mock_transport)
    assert await client.call_tool("tool", {}) == expected


@pytest.mark.asyncio
async def test_stdio_eof_fails_pending_and_rejects_new_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-1: peer exit must fail pending requests instead of hanging to timeout."""
    transport = StdioTransport("missing")
    loop = asyncio.get_running_loop()
    pending: asyncio.Future = loop.create_future()
    settled: asyncio.Future = loop.create_future()
    settled.set_result({"id": "done", "result": {}})
    transport._pending["1"] = pending
    transport._pending["done"] = settled

    class Lines:
        async def readline(self) -> bytes:
            return b""

    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()

    with pytest.raises(ConnectionError, match="exited"):
        await asyncio.wait_for(asyncio.ensure_future(pending), timeout=2)
    assert settled.result() == {"id": "done", "result": {}}
    with pytest.raises(ConnectionError, match="exited"):
        await transport.send_request("ping")


@pytest.mark.asyncio
async def test_stdio_close_fails_pending() -> None:
    """B8-1: close() must not leave in-flight requests hanging either."""
    transport = StdioTransport("missing")
    pending: asyncio.Future = asyncio.get_running_loop().create_future()
    transport._pending["1"] = pending
    await transport.close()
    with pytest.raises(ConnectionError, match="closed"):
        await asyncio.wait_for(asyncio.ensure_future(pending), timeout=2)


@pytest.mark.asyncio
async def test_call_tool_result_reports_is_error(
    mock_transport: AsyncMock,
) -> None:
    """B8-2: structured result exposes isError; call_tool behavior unchanged."""
    mock_transport.send_request.return_value = {
        "content": [{"type": "text", "text": "boom"}],
        "isError": True,
    }
    client = McpClient("name", mock_transport)
    result = await client.call_tool_result("tool", {})
    assert isinstance(result, ToolCallResult)
    assert result.is_error is True
    assert result.content == [{"type": "text", "text": "boom"}]
    assert result.text == "boom"
    assert await client.call_tool("tool", {}) == "boom"

    mock_transport.send_request.return_value = {
        "content": [{"type": "text", "text": "ok"}]
    }
    clean = await client.call_tool_result("tool", {})
    assert clean.is_error is False
    assert clean.text == "ok"


@pytest.mark.asyncio
async def test_list_tools_follows_next_cursor(mock_transport: AsyncMock) -> None:
    """B8-3: tools/list must loop through pages until nextCursor is gone."""
    mock_transport.send_request.side_effect = [
        {"tools": [{"name": "a"}], "nextCursor": "c1"},
        {"tools": [{"name": "b"}], "nextCursor": "c2"},
        {"tools": [{"name": "c"}]},
    ]
    client = McpClient("name", mock_transport)
    assert [t["name"] for t in await client.list_tools()] == ["a", "b", "c"]
    calls = mock_transport.send_request.await_args_list
    assert calls[0].args == ("tools/list", None)
    assert calls[1].args == ("tools/list", {"cursor": "c1"})
    assert calls[2].args == ("tools/list", {"cursor": "c2"})


@pytest.mark.asyncio
async def test_stdio_answers_server_initiated_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-4: ping with falsy id 0 is answered; a failed write drops the reply."""
    transport = StdioTransport("missing")
    written: list[bytes] = []

    class FakeStdin:
        def write(self, data: bytes) -> None:
            if b"poke" in data:
                raise BrokenPipeError("server gone")
            written.append(data)

        async def drain(self) -> None:
            return None

    class Lines:
        def __init__(self) -> None:
            self.items = iter(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 0, "method": "ping"}).encode()
                    + b"\n",
                    json.dumps(
                        {"jsonrpc": "2.0", "id": "r2", "method": "custom/poke"}
                    ).encode()
                    + b"\n",
                    b"",
                ]
            )

        async def readline(self) -> bytes:
            return next(self.items)

    monkeypatch.setattr(transport, "_stdin", lambda: FakeStdin())
    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()
    replies = [json.loads(item.decode()) for item in written]
    assert {"jsonrpc": "2.0", "id": 0, "result": {}} in replies
    assert [r for r in replies if r.get("id") == "r2"] == []


@pytest.mark.asyncio
async def test_stdio_answers_unknown_server_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-4: non-ping inbound requests get -32601 method-not-found."""
    transport = StdioTransport("missing")
    written: list[bytes] = []

    class FakeStdin:
        def write(self, data: bytes) -> None:
            written.append(data)

        async def drain(self) -> None:
            return None

    class Lines:
        def __init__(self) -> None:
            self.items = iter(
                [
                    json.dumps(
                        {"jsonrpc": "2.0", "id": "r9", "method": "tools/list"}
                    ).encode()
                    + b"\n",
                    b"",
                ]
            )

        async def readline(self) -> bytes:
            return next(self.items)

    monkeypatch.setattr(transport, "_stdin", lambda: FakeStdin())
    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()
    assert [json.loads(item.decode()) for item in written] == [
        {
            "jsonrpc": "2.0",
            "id": "r9",
            "error": {"code": -32601, "message": "Method not found: tools/list"},
        }
    ]


@pytest.mark.asyncio
async def test_stdio_drops_server_reply_when_not_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-4: no stdin (never connected) must not crash the reader loop."""
    transport = StdioTransport("missing")

    class Lines:
        def __init__(self) -> None:
            self.items = iter(
                [
                    json.dumps(
                        {"jsonrpc": "2.0", "id": "r1", "method": "ping"}
                    ).encode()
                    + b"\n",
                    b"",
                ]
            )

        async def readline(self) -> bytes:
            return next(self.items)

    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()  # real _stdin raises RuntimeError; swallowed


def test_stdio_request_timeout_is_configurable() -> None:
    """B8-5: timeout knob exists, defaults to 120, wired via create_transport."""
    assert StdioTransport("cmd")._timeout == 120
    assert StdioTransport("cmd", timeout=7)._timeout == 7
    via_config = create_transport({"command": "cmd", "timeout": 7})
    assert isinstance(via_config, StdioTransport)
    assert via_config._timeout == 7
    legacy = create_transport({"command": "cmd", "args": ["a"], "env": {"K": "V"}})
    assert isinstance(legacy, StdioTransport)
    assert legacy._timeout == 120


@pytest.mark.asyncio
async def test_stdio_send_request_honors_configured_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-5: the configured timeout actually bounds send_request (was 120s)."""
    transport = StdioTransport("cmd", timeout=0.05)

    class FakeStdin:
        def write(self, data: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

    monkeypatch.setattr(transport, "_stdin", lambda: FakeStdin())
    with pytest.raises(TimeoutError):
        await transport.send_request("ping")


@pytest.mark.asyncio
async def test_stdio_response_with_falsy_id_resolves_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8-6: numeric id 0 must match a pending request (not a notification)."""
    transport = StdioTransport("missing")
    pending: asyncio.Future = asyncio.get_running_loop().create_future()
    transport._pending[0] = pending  # type: ignore[assignment]

    class Lines:
        def __init__(self) -> None:
            self.items = iter(
                [
                    json.dumps(
                        {"jsonrpc": "2.0", "id": 0, "result": {"ok": True}}
                    ).encode()
                    + b"\n",
                    b"",
                ]
            )

        async def readline(self) -> bytes:
            return next(self.items)

    monkeypatch.setattr(transport, "_stdout", lambda: Lines())
    await transport._read_stdout()
    assert await asyncio.wait_for(asyncio.ensure_future(pending), timeout=2) == {
        "jsonrpc": "2.0",
        "id": 0,
        "result": {"ok": True},
    }

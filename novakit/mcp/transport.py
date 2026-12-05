from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import aiohttp

from novakit.tasks.process import EnvPolicy

log = logging.getLogger(__name__)

_MCP_VERSION = "2025-03-26"


class McpError(Exception):
    def __init__(self, code: int, message: str, data: object = None) -> None:
        self.code = code
        self.message = message
        self.data = data
        super().__init__(f"[{code}] {message}")


class McpTransport(ABC):
    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def send_request(self, method: str, params: dict | None = None) -> dict: ...

    @abstractmethod
    async def send_notification(
        self, method: str, params: dict | None = None
    ) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...


class StdioTransport(McpTransport):
    """Spawn an MCP server as a child process and talk JSON-RPC over stdio.

    By default the child sees only a minimal ``PATH`` baseline plus the
    explicit ``env`` dict, not the whole parent environment (which can carry
    secrets such as API keys). Pass an ``env_policy`` with ``inherit=True``
    or an ``allow`` whitelist when the server needs more.
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 120,
        env_policy: EnvPolicy | None = None,
    ) -> None:
        self._command = command
        self._args = args or []
        self._env = env or {}
        self._timeout = timeout
        self._env_policy = env_policy
        self._process: asyncio.subprocess.Process | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._request_id = 0
        self._eof = False

    def _next_id(self) -> str:
        self._request_id += 1
        return str(self._request_id)

    def _stdin(self) -> asyncio.StreamWriter:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("MCP stdio transport is not connected")
        return self._process.stdin

    def _stdout(self) -> asyncio.StreamReader:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("MCP stdio transport is not connected")
        return self._process.stdout

    def _fail_pending(self, message: str) -> None:
        while self._pending:
            _, future = self._pending.popitem()
            if not future.done():
                future.set_exception(ConnectionError(message))

    async def connect(self) -> None:
        if self._env_policy is None:
            merged_env = EnvPolicy().build()
        else:
            merged_env = self._env_policy.build()
        merged_env.update(self._env)
        self._eof = False
        self._process = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=merged_env,
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._start_stderr_reader()

    def _start_stderr_reader(self) -> None:
        async def _read_stderr() -> None:
            proc = self._process
            # Narrowed once: connect() always sets the process before this
            # reader starts; without a process there is nothing to drain.
            assert proc is not None and proc.stderr is not None
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                log.debug("MCP stderr: %s", line.decode().rstrip())

        # Held on the instance, unlike the stdout reader: nothing else reaches
        # this task, so if it were collected stderr would stop being drained,
        # the pipe would fill, and the MCP server would block on its next write.
        self._stderr_task = asyncio.create_task(_read_stderr())

    async def send_request(self, method: str, params: dict | None = None) -> dict:
        if self._eof:
            raise ConnectionError("MCP stdio server exited (EOF)")
        req_id = self._next_id()
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[req_id] = future
        try:
            stdin = self._stdin()
            stdin.write((json.dumps(payload) + "\n").encode())
            await stdin.drain()
            result = await asyncio.wait_for(future, timeout=self._timeout)
        finally:
            self._pending.pop(req_id, None)
        if "error" in result:
            err = result["error"]
            raise McpError(err.get("code", 0), err.get("message", str(err)))
        return result.get("result", {})

    async def send_notification(self, method: str, params: dict | None = None) -> None:
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
        }
        stdin = self._stdin()
        stdin.write((json.dumps(payload) + "\n").encode())
        await stdin.drain()

    async def _read_stdout(self) -> None:
        stdout = self._stdout()
        while True:
            line = await stdout.readline()
            if not line:
                self._eof = True
                self._fail_pending("MCP stdio server exited (EOF)")
                break
            try:
                msg = json.loads(line.decode())
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            req_id = msg.get("id")
            if "method" in msg and req_id is not None:
                await self._answer_server_request(req_id, msg.get("method"))
            elif req_id is not None and req_id in self._pending:
                future = self._pending.pop(req_id)
                if not future.done():
                    future.set_result(msg)
            elif req_id is not None:
                log.debug("MCP got response for unknown request %s", req_id)
            else:
                log.debug("MCP notification: %s", msg.get("method", msg))

    async def _answer_server_request(self, req_id: object, method: object) -> None:
        if method == "ping":
            payload: dict[str, object] = {"jsonrpc": "2.0", "id": req_id, "result": {}}
        else:
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        try:
            stdin = self._stdin()
        except RuntimeError:
            log.debug("MCP dropping reply to %r: transport not connected", method)
            return
        try:
            stdin.write((json.dumps(payload) + "\n").encode())
            await stdin.drain()
        except (OSError, RuntimeError) as exc:
            log.debug("MCP reply to server request %r failed: %s", method, exc)

    async def close(self) -> None:
        self._fail_pending("MCP stdio transport closed")
        for task in (self._reader_task, self._stderr_task):
            if task is None:
                continue
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                # The reader tasks were just cancelled.
                pass
        self._reader_task = None
        self._stderr_task = None
        if self._process and self._process.returncode is None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()


class HttpTransport(McpTransport):
    def __init__(
        self, url: str, headers: dict[str, str] | None = None, timeout: int = 120
    ) -> None:
        self._url = url
        self._headers = headers or {}
        self._timeout = timeout
        self._session: aiohttp.ClientSession | None = None
        self._request_id = 0

    def _next_id(self) -> str:
        self._request_id += 1
        return str(self._request_id)

    def _client(self) -> aiohttp.ClientSession:
        if self._session is None:
            raise RuntimeError("MCP http transport is not connected")
        return self._session

    async def connect(self) -> None:
        import aiohttp

        self._session = aiohttp.ClientSession(
            headers={"Content-Type": "application/json", **self._headers},
            timeout=aiohttp.ClientTimeout(total=self._timeout),
        )

    async def send_request(self, method: str, params: dict | None = None) -> dict:
        req_id = self._next_id()
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        async with self._client().post(self._url, json=payload) as resp:
            result = await resp.json()
        if "error" in result:
            err = result["error"]
            raise McpError(err.get("code", 0), err.get("message", str(err)))
        return result.get("result", {})

    async def send_notification(self, method: str, params: dict | None = None) -> None:
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
        }
        async with self._client().post(self._url, json=payload) as resp:
            await resp.read()

    async def close(self) -> None:
        if self._session:
            await self._session.close()


def create_transport(config: dict) -> McpTransport:
    """Build a transport from a server config mapping.

    The stdio branch accepts ``command`` plus optional ``args``, ``env``,
    ``timeout``, ``inherit_env`` (bool, default False), and ``env_allow``
    (list of variable names). When either ``inherit_env`` or ``env_allow``
    appears, an :class:`EnvPolicy` filters the inherited environment while
    the explicit ``env`` dict still overrides on top; without either key the
    transport default applies (minimal ``PATH`` baseline plus ``env``),
    matching the ``EnvPolicy`` default.
    """
    if "command" in config:
        env_policy: EnvPolicy | None = None
        if "inherit_env" in config or "env_allow" in config:
            allow = config.get("env_allow")
            env_policy = EnvPolicy(
                inherit=config.get("inherit_env", False),
                allow=None if allow is None else frozenset(allow),
            )
        return StdioTransport(
            command=config["command"],
            args=config.get("args"),
            env=config.get("env"),
            timeout=config.get("timeout", 120),
            env_policy=env_policy,
        )
    if "url" in config:
        return HttpTransport(
            url=config["url"],
            headers=config.get("headers"),
            timeout=config.get("timeout", 120),
        )
    raise ValueError("MCP server config must have either 'command' or 'url'")

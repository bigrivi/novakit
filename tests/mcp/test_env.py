"""Direct tests for stdio environment filtering and its config mapping."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from novakit.mcp.transport import StdioTransport, create_transport
from novakit.tasks import EnvPolicy


class _Stdin:
    def write(self, data: bytes) -> None:
        return None

    async def drain(self) -> None:
        return None


class _Stdout:
    async def readline(self) -> bytes:
        return b""


def _process() -> SimpleNamespace:
    return SimpleNamespace(
        stdin=_Stdin(), stdout=_Stdout(), stderr=_Stdout(), returncode=0
    )


@pytest.mark.asyncio
async def test_stdio_connect_uses_path_baseline_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVAKIT_TEST_KEEP", "parent")
    create = AsyncMock(return_value=_process())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    transport = StdioTransport("cmd", env={"NOVAKIT_TEST_EXTRA": "1"})
    try:
        await transport.connect()
    finally:
        await transport.close()
    env = create.await_args.kwargs["env"]
    assert env["NOVAKIT_TEST_EXTRA"] == "1"
    assert "NOVAKIT_TEST_KEEP" not in env
    if "PATH" in os.environ:
        assert env.get("PATH") == os.environ["PATH"]


@pytest.mark.asyncio
async def test_stdio_env_policy_whitelist_with_explicit_env_winning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVAKIT_TEST_KEEP", "parent")
    monkeypatch.setenv("NOVAKIT_TEST_DROP", "parent")
    create = AsyncMock(return_value=_process())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    transport = StdioTransport(
        "cmd",
        env={"NOVAKIT_TEST_FROM_POLICY": "explicit", "NOVAKIT_TEST_DIRECT": "d"},
        env_policy=EnvPolicy(
            inherit=True,
            allow=frozenset({"NOVAKIT_TEST_KEEP"}),
            extra={"NOVAKIT_TEST_FROM_POLICY": "policy"},
        ),
    )
    try:
        await transport.connect()
    finally:
        await transport.close()
    env = create.await_args.kwargs["env"]
    assert env["NOVAKIT_TEST_KEEP"] == "parent"
    assert env["NOVAKIT_TEST_FROM_POLICY"] == "explicit"
    assert env["NOVAKIT_TEST_DIRECT"] == "d"
    assert "NOVAKIT_TEST_DROP" not in env
    assert "PATH" not in env


@pytest.mark.asyncio
async def test_stdio_env_policy_no_inherit_only_uses_extra_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVAKIT_TEST_KEEP", "parent")
    create = AsyncMock(return_value=_process())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    transport = StdioTransport(
        "cmd",
        env={"NOVAKIT_TEST_DIRECT": "d"},
        env_policy=EnvPolicy(inherit=False, extra={"NOVAKIT_TEST_EXTRA": "1"}),
    )
    try:
        await transport.connect()
    finally:
        await transport.close()
    assert create.await_args.kwargs["env"] == {
        **({} if "PATH" not in os.environ else {"PATH": os.environ["PATH"]}),
        "NOVAKIT_TEST_EXTRA": "1",
        "NOVAKIT_TEST_DIRECT": "d",
    }


def test_create_transport_env_keys_map_to_policy() -> None:
    via_both = create_transport(
        {"command": "cmd", "inherit_env": False, "env_allow": ["A"]}
    )
    assert isinstance(via_both, StdioTransport)
    assert via_both._env_policy == EnvPolicy(inherit=False, allow=frozenset({"A"}))
    via_allow = create_transport({"command": "cmd", "env_allow": ["A"]})
    assert isinstance(via_allow, StdioTransport)
    assert via_allow._env_policy == EnvPolicy(inherit=False, allow=frozenset({"A"}))
    via_inherit = create_transport({"command": "cmd", "inherit_env": False})
    assert isinstance(via_inherit, StdioTransport)
    assert via_inherit._env_policy == EnvPolicy(inherit=False)


def test_create_transport_without_env_keys_defers_to_default_policy() -> None:
    legacy = create_transport({"command": "cmd", "env": {"K": "V"}})
    assert isinstance(legacy, StdioTransport)
    assert legacy._env_policy is None
    assert legacy._env == {"K": "V"}

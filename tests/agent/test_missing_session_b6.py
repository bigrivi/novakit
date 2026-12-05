"""B6: 未知的显式 session_id 不得静默新建会话。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import pytest

from novakit import Agent, AgentOptions
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import Done, LLMProvider, TextDelta
from novakit.session import SessionNotFoundError


@dataclass
class MinimalConfig:
    model: str = "test"
    provider: str = "test"
    max_iterations: int = 3
    reasoning_effort: str | None = None


class ScriptedProvider(LLMProvider):
    """只回一段文本的离线 provider。"""

    async def chat(
        self,
        messages: list,
        model: str = "m",
        stream: bool = False,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Done:
        return Done(content="summary")

    async def chat_stream(
        self,
        messages: list,
        model: str = "m",
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[object, None]:
        await asyncio.sleep(0)
        yield TextDelta(content="ok")

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


async def _collect(agent: Agent, text: str, **kwargs: Any) -> list[AgentEventFrame]:
    return [frame async for frame in agent.chat_stream(text, **kwargs)]


@pytest.mark.asyncio
async def test_b6_error_mode_raises_on_unknown_id() -> None:
    # Arrange: 默认即 error 模式 + 不存在的显式 id。
    agent = Agent(MinimalConfig(), ScriptedProvider())
    # Act/Assert: 抛错且消息含传入 id,未建会话。
    with pytest.raises(SessionNotFoundError, match="does-not-exist"):
        await _collect(agent, "hi", session_id="does-not-exist")
    assert agent.session.get_current_session() is None


@pytest.mark.asyncio
async def test_b6_explicit_error_mode_raises_on_unknown_id() -> None:
    # Arrange: 显式 error 模式 + 不存在的显式 id。
    agent = Agent(
        MinimalConfig(),
        ScriptedProvider(),
        options=AgentOptions(missing_session="error"),
    )
    # Act/Assert: 抛错且消息含传入 id,未建会话。
    with pytest.raises(SessionNotFoundError, match="does-not-exist"):
        await _collect(agent, "hi", session_id="does-not-exist")
    assert agent.session.get_current_session() is None


@pytest.mark.asyncio
async def test_b6_create_mode_warns_and_creates_new(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange: 显式 create 模式 + 不存在的显式 id。
    agent = Agent(
        MinimalConfig(),
        ScriptedProvider(),
        options=AgentOptions(missing_session="create"),
    )
    # Act: 照常建新会话。
    with caplog.at_level(logging.WARNING, logger="novakit.agent.session"):
        frames = await _collect(agent, "hi", session_id="does-not-exist")
    # Assert: SESSION 给出不同新 id,且 warning 含传入 id。
    assert frames[0][0] is AgentEvent.SESSION
    assert frames[0][1] != "does-not-exist"
    assert frames[-1][0] is AgentEvent.DONE
    assert any("does-not-exist" in r.getMessage() for r in caplog.records)
    assert agent.session.get_current_session() is not None


@pytest.mark.asyncio
async def test_b6_none_session_id_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange: 默认模式,不传 id。
    agent = Agent(MinimalConfig(), ScriptedProvider())
    # Act: 正常新建。
    with caplog.at_level(logging.WARNING, logger="novakit.agent.session"):
        frames = await _collect(agent, "hi")
    # Assert: 首帧 SESSION、尾帧 DONE,且无“未找到”告警。
    assert frames[0][0] is AgentEvent.SESSION
    assert frames[-1][0] is AgentEvent.DONE
    assert all("not found" not in r.getMessage() for r in caplog.records)

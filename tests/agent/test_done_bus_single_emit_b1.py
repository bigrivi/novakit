"""B1: bus DONE exactly once per terminal state; stream golden unchanged."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from novakit import Agent, AgentOptions
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import Done, LLMProvider, TextDelta, ToolCall, ToolResult
from novakit.tools import ToolRegistry, tool


@dataclass
class MinimalConfig:
    model: str = "test"
    provider: str = "test"
    max_iterations: int = 5
    reasoning_effort: str | None = None


class ScriptedProvider(LLMProvider):
    """按脚本逐轮产出事件的离线 provider。"""

    def __init__(self, scripts: list[list[object]]) -> None:
        self._scripts = scripts
        self._index = 0

    async def chat(
        self,
        messages: list,
        model: str = "m",
        stream: bool = False,
        tools: list[dict] | None = None,
        **kwargs: object,
    ) -> Done:
        return Done(content="summary")

    async def chat_stream(
        self,
        messages: list,
        model: str = "m",
        tools: list[dict] | None = None,
        **kwargs: object,
    ) -> AsyncGenerator[object, None]:
        script = self._scripts[min(self._index, len(self._scripts) - 1)]
        self._index += 1
        for item in script:
            await asyncio.sleep(0)
            yield item

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


def _ask_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @tool(name="ask", parameters={})
    async def ask() -> ToolResult:
        return ToolResult(content="need more", requires_input=True)

    registry.register(ask, name="ask")
    return registry


@pytest.mark.asyncio
async def test_completed_stream_golden_and_bus_once() -> None:
    # Arrange: 纯文本轮 + DONE 订阅计数。
    agent = Agent(MinimalConfig(), ScriptedProvider([[TextDelta(content="hi")]]))
    seen: list[AgentEventFrame] = []
    agent.on(AgentEvent.DONE, lambda event, data=None: seen.append((event, data)))
    # Act: 跑一轮。
    frames = [frame async for frame in agent.chat_stream("hello")]
    # Assert: 流帧序列 golden 不变。
    assert [event for event, _ in frames] == [
        AgentEvent.SESSION,
        AgentEvent.START,
        AgentEvent.TURN_START,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_DELTA,
        AgentEvent.TEXT_END,
        AgentEvent.TURN_END,
        AgentEvent.DONE,
    ]
    assert frames[-1][1] == {"reason": "completed", "content": "hi"}
    # Assert: bus DONE 恰好一次。
    assert len(seen) == 1
    assert seen[0][1] == {"reason": "completed", "content": "hi"}


@pytest.mark.asyncio
async def test_stopped_stream_golden_and_bus_once() -> None:
    # Arrange: TURN_START 触发中断 + DONE 订阅计数。
    agent = Agent(MinimalConfig(), ScriptedProvider([[TextDelta(content="late")]]))
    seen: list[AgentEventFrame] = []
    agent.on(AgentEvent.DONE, lambda event, data=None: seen.append((event, data)))

    def stopper(event: AgentEvent, data: object = None) -> None:
        agent.interrupt()

    agent.on(AgentEvent.TURN_START, stopper)
    # Act: 跑一轮。
    frames = [frame async for frame in agent.chat_stream("hello")]
    # Assert: 流帧序列 golden 不变。
    assert [event for event, _ in frames] == [
        AgentEvent.SESSION,
        AgentEvent.START,
        AgentEvent.TURN_START,
        AgentEvent.TURN_END,
        AgentEvent.DONE,
    ]
    assert frames[-1][1]["reason"] == "stopped"
    # Assert: bus DONE 恰好一次。
    assert len(seen) == 1
    assert seen[0][1]["reason"] == "stopped"


@pytest.mark.asyncio
async def test_requires_input_stream_golden_and_bus_once() -> None:
    # Arrange: 工具要求输入 + DONE 订阅计数。
    provider = ScriptedProvider(
        [
            [ToolCall(id="c1", name="ask", arguments="{}")],
            [TextDelta(content="never")],
        ]
    )
    agent = Agent(
        MinimalConfig(), provider, options=AgentOptions(tools=_ask_registry())
    )
    seen: list[AgentEventFrame] = []
    agent.on(AgentEvent.DONE, lambda event, data=None: seen.append((event, data)))
    # Act: 跑一轮。
    frames = [frame async for frame in agent.chat_stream("go")]
    # Assert: 流帧序列 golden 不变。
    assert [event for event, _ in frames] == [
        AgentEvent.SESSION,
        AgentEvent.START,
        AgentEvent.TURN_START,
        AgentEvent.TOOL_CALL,
        AgentEvent.TOOL_RESULT,
        AgentEvent.TURN_END,
        AgentEvent.DONE,
    ]
    assert frames[-1][1]["reason"] == "requires_input"
    # Assert: bus DONE 恰好一次。
    assert len(seen) == 1
    assert seen[0][1]["reason"] == "requires_input"

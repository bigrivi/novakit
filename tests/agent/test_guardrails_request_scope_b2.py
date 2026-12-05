"""B2: ToolGuardrails 按请求隔离、有界窗口、sha256 与 per-request 工厂。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from novakit import Agent, AgentOptions
from novakit.agent.tool_guardrails import GuardrailAction, ToolGuardrails
from novakit.events import AgentEvent
from novakit.llm import Done, LLMProvider, TextDelta, ToolCall, ToolResult
from novakit.tools import ToolRegistry, tool


@dataclass
class MinimalConfig:
    model: str = "test"
    provider: str = "test"
    max_iterations: int = 8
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


class AlternatingProvider(LLMProvider):
    """每轮交替产出相同工具调用与文本,每请求前由测试复位。"""

    def __init__(self) -> None:
        self.tool_first = True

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
        await asyncio.sleep(0)
        if self.tool_first:
            self.tool_first = False
            yield ToolCall(id="c1", name="echo", arguments='{"t":"x"}')
        else:
            yield TextDelta(content="ok")

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


def _echo_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @tool(name="echo", parameters={"properties": {"t": {"type": "string"}}})
    async def echo(t: str = "") -> ToolResult:
        return ToolResult(content=f"echo:{t}")

    registry.register(echo, name="echo")
    return registry


def _tool_contents(frames: list) -> list[str]:
    return [
        data["result"].content
        for event, data in frames
        if event is AgentEvent.TOOL_RESULT
    ]


@pytest.mark.asyncio
async def test_same_request_six_identical_calls_still_halt() -> None:
    # Arrange: 同一请求内连续 6 次相同调用。
    scripts = [
        [ToolCall(id=f"c{i}", name="echo", arguments='{"t":"x"}')] for i in range(6)
    ] + [[TextDelta(content="done")]]
    agent = Agent(
        MinimalConfig(),
        ScriptedProvider(scripts),
        options=AgentOptions(tools=_echo_registry()),
    )
    # Act: 跑一轮(同一请求 6 次相同调用)。
    frames = [frame async for frame in agent.chat_stream("go")]
    # Assert: 第 6 次被 HALT 熔断。
    contents = _tool_contents(frames)
    assert len(contents) == 6
    assert "repeating" in contents[5]


@pytest.mark.asyncio
async def test_independent_requests_do_not_accumulate() -> None:
    # Arrange: 同一 agent 上 7 个独立请求,每请求 1 次相同调用。
    provider = AlternatingProvider()
    agent = Agent(
        MinimalConfig(), provider, options=AgentOptions(tools=_echo_registry())
    )
    # Act: 逐个跑 7 个请求。
    all_contents: list[str] = []
    for _ in range(7):
        provider.tool_first = True
        frames = [frame async for frame in agent.chat_stream("go")]
        all_contents.extend(_tool_contents(frames))
    # Assert: 7 次都不触发 HALT(跨请求不清零则第 6 次必 HALT)。
    assert len(all_contents) == 7
    assert all("repeating" not in content for content in all_contents)


def test_calls_window_is_bounded() -> None:
    # Arrange: 默认阈值的 guardrails。
    guardrails = ToolGuardrails()
    # Act: 观察 50 次互不相同的读调用。
    for index in range(50):
        assert guardrails.observe("read", {"p": str(index)}, True) in (
            GuardrailAction.ALLOW,
            GuardrailAction.WARN,
        )
    # Assert: _calls 只保留判定窗口。
    assert (
        len(guardrails._calls)
        <= max(guardrails.max_same_call, guardrails.max_no_write_reads) + 1
    )


def test_hash_args_uses_sha256_with_legacy_truncation() -> None:
    # Arrange: 确定性参数。
    args = {"b": 1, "a": 2}
    raw = json.dumps(args, sort_keys=True, default=str)
    # Act/Assert: sha256 截断 16 字符,与 md5 结果不同。
    assert (
        ToolGuardrails._hash_args(args) == hashlib.sha256(raw.encode()).hexdigest()[:16]
    )
    assert ToolGuardrails._hash_args(args) != hashlib.md5(raw.encode()).hexdigest()[:16]


@pytest.mark.asyncio
async def test_guardrails_factory_builds_fresh_instance_per_request() -> None:
    # Arrange: 计数工厂 + 每请求 1 次相同调用。
    created: list[ToolGuardrails] = []

    def factory() -> ToolGuardrails:
        guardrails = ToolGuardrails()
        created.append(guardrails)
        return guardrails

    provider = AlternatingProvider()
    agent = Agent(
        MinimalConfig(),
        provider,
        options=AgentOptions(tools=_echo_registry(), guardrails_factory=factory),
    )
    # Act: 跑两个请求。
    for _ in range(2):
        provider.tool_first = True
        frames = [frame async for frame in agent.chat_stream("go")]
        assert all("repeating" not in content for content in _tool_contents(frames))
    # Assert: 每请求恰好新建一次,且 agent 持有最新实例。
    assert len(created) == 2
    assert agent._guardrails is created[-1]

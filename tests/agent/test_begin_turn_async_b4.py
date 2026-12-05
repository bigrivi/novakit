"""B4: sync and async begin_turn hooks both fire with the four kwargs."""

from __future__ import annotations

import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.agent.ports import AgentPorts
from novakit.llm import TextDelta


class ScriptedProvider:
    """Minimal offline provider yielding one text delta."""

    def __init__(self) -> None:
        self.seen: list = []

    async def chat(self, *args: object, **kwargs: object) -> object:
        from novakit.llm import Done

        return Done(content="ok")

    async def chat_stream(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.seen.append((args, kwargs))
        yield TextDelta(content="ok")

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


async def _collect(agent: Agent, text: str) -> list:
    return [frame async for frame in agent.chat_stream(text)]


@pytest.mark.asyncio
async def test_b4_sync_begin_turn_receives_four_kwargs() -> None:
    # Arrange: sync hook recording its kwargs.
    seen: dict = {}

    def hook(**kwargs: object) -> None:
        seen.update(kwargs)

    agent = Agent(
        AgentConfig(model="test"),
        ScriptedProvider(),  # type: ignore[arg-type]
        options=AgentOptions(ports=AgentPorts(begin_turn=hook)),
    )
    # Act.
    await _collect(agent, "hi")
    # Assert: executed eagerly with all four keyword arguments.
    assert set(seen) == {"session_id", "checkpoint_id", "label", "workspace"}


@pytest.mark.asyncio
async def test_b4_async_begin_turn_is_awaited() -> None:
    # Arrange: async hook recording its kwargs.
    seen: dict = {}

    async def hook(**kwargs: object) -> None:
        seen.update(kwargs)

    agent = Agent(
        AgentConfig(model="test"),
        ScriptedProvider(),  # type: ignore[arg-type]
        options=AgentOptions(ports=AgentPorts(begin_turn=hook)),
    )
    # Act.
    await _collect(agent, "hi")
    # Assert: coroutine body actually ran (no silent skip / never-awaited).
    assert set(seen) == {"session_id", "checkpoint_id", "label", "workspace"}


@pytest.mark.asyncio
async def test_b4_begin_turn_error_propagates() -> None:
    # Arrange: sync and async hooks that raise.
    def sync_boom(**kwargs: object) -> None:
        raise ValueError("sync boom")

    async def async_boom(**kwargs: object) -> None:
        raise ValueError("async boom")

    for hook in (sync_boom, async_boom):
        agent = Agent(
            AgentConfig(model="test"),
            ScriptedProvider(),  # type: ignore[arg-type]
            options=AgentOptions(ports=AgentPorts(begin_turn=hook)),
        )
        # Act/Assert: hook errors propagate (unchanged behavior).
        with pytest.raises(ValueError, match="boom"):
            await _collect(agent, "hi")

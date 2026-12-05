"""Agent.create: flat AgentOptions mirror, subclassing, equivalence."""

from __future__ import annotations

import asyncio

import pytest

from novakit import Agent, AgentOptions, CoreAgentConfig
from novakit.agent.ports import AgentPorts
from novakit.agent.tool_guardrails import ToolGuardrails
from novakit.compaction.config import CompactionConfig
from novakit.constants import DEFAULT_AGENT_KEY
from novakit.events import AgentEvent, EventBus
from novakit.llm import ToolResult
from novakit.session import InMemorySession, SessionNotFoundError
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool
from novakit.tools.approval import InMemoryApprovalManager


def _config() -> CoreAgentConfig:
    return CoreAgentConfig(model="m")


@pytest.mark.asyncio
async def test_create_minimal_runs_one_turn() -> None:
    # Arrange: bare config plus a one-answer script.
    agent = Agent.create(_config(), ScriptedProvider([Turn.text("hello")]))
    # Act.
    result = await agent.run("hi")
    # Assert.
    assert result.text == "hello"
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_create_session_is_injected_object() -> None:
    # Arrange: caller-owned session.
    session = InMemorySession()
    agent = Agent.create(
        _config(), ScriptedProvider([Turn.text("ok")]), session=session
    )
    # Act/Assert: identity holds and the run persists there.
    assert agent.session is session
    result = await agent.run("hi")
    assert result.session_id is not None


@pytest.mark.asyncio
async def test_create_tools_registry_runs_tool() -> None:
    # Arrange: registry with one canned tool.
    @tool(name="create_time", description="Canned time.")
    async def create_time() -> ToolResult:
        """Return a fixed time."""
        return ToolResult(content="12:00")

    registry = ToolRegistry()
    registry.register(create_time)
    agent = Agent.create(
        _config(),
        ScriptedProvider(
            [Turn.tool_call("create_time", {}), Turn.text("The time is 12:00")]
        ),
        tools=registry,
    )
    # Act.
    result = await agent.run("What time is it?")
    # Assert: the injected registry served the call.
    assert agent.tool_registry is registry
    assert result.text == "The time is 12:00"
    assert result.tool_calls[0].name == "create_time"


@pytest.mark.asyncio
async def test_create_events_bus_receives_done() -> None:
    # Arrange: caller-owned bus with a DONE recorder.
    bus = EventBus()
    seen: list[object] = []
    bus.on(AgentEvent.DONE, lambda event, data=None: seen.append(data))
    agent = Agent.create(_config(), ScriptedProvider([Turn.text("ok")]), events=bus)
    # Act.
    await agent.run("hi")
    # Assert.
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_create_system_prompt_reaches_provider() -> None:
    # Arrange: prompt plus a script that records the request.
    provider = ScriptedProvider([Turn.text("ok")])
    agent = Agent.create(_config(), provider, system_prompt="you are brief")
    # Act.
    await agent.run("hi")
    # Assert: the prompt is part of the model-facing messages.
    assert any("you are brief" in str(m) for m in provider.requests[0].messages)


def test_create_agent_key_defaults_and_overrides() -> None:
    # Arrange/Act: default vs explicit key.
    defaulted = Agent.create(_config(), ScriptedProvider([Turn.text("x")]))
    keyed = Agent.create(_config(), ScriptedProvider([Turn.text("x")]), agent_key="k1")
    # Assert.
    assert defaulted.agent_key == DEFAULT_AGENT_KEY
    assert keyed.agent_key == "k1"


def test_create_hierarchy_and_allowed_tools() -> None:
    # Arrange: parent plus child markers.
    parent = Agent.create(_config(), ScriptedProvider([Turn.text("p")]))
    # Act.
    child = Agent.create(
        _config(),
        ScriptedProvider([Turn.text("c")]),
        parent_agent=parent,
        is_sub_agent=True,
        depth=2,
        allowed_tools=frozenset({"create_time"}),
    )
    # Assert: markers land on the child.
    assert child.parent_agent is parent
    assert child.is_sub_agent is True
    assert child.depth == 2
    assert child.allowed_tools == frozenset({"create_time"})


def test_create_guardrails_object_used_as_is() -> None:
    # Arrange: explicit guardrails without a factory.
    guardrails = ToolGuardrails()
    agent = Agent.create(
        _config(), ScriptedProvider([Turn.text("x")]), guardrails=guardrails
    )
    # Act/Assert: the same object drives the run.
    assert agent._guardrails is guardrails


@pytest.mark.asyncio
async def test_create_guardrails_factory_rebuilds_per_request() -> None:
    # Arrange: factory minting a fresh instance per request.
    made: list[ToolGuardrails] = []
    provider = ScriptedProvider([Turn.text("one"), Turn.text("two")])

    def factory() -> ToolGuardrails:
        guardrails = ToolGuardrails()
        made.append(guardrails)
        return guardrails

    agent = Agent.create(_config(), provider, guardrails_factory=factory)
    # Act: two requests.
    await agent.run("one")
    await agent.run("two")
    # Assert: one fresh instance per request, and it drives the agent.
    assert len(made) == 2
    assert agent._guardrails is made[-1]


def test_create_ports_approval_used() -> None:
    # Arrange: caller-owned approval manager via ports.
    manager = InMemoryApprovalManager()
    agent = Agent.create(
        _config(),
        ScriptedProvider([Turn.text("x")]),
        ports=AgentPorts(approval=manager),
    )
    # Act/Assert.
    assert agent._approval is manager


@pytest.mark.asyncio
async def test_create_default_missing_session_rejects_unknown_id() -> None:
    # Arrange: 默认即 error 模式。
    agent = Agent.create(_config(), ScriptedProvider([Turn.text("x")]))
    # Act/Assert: 未知显式 id 在建会话前被拒。
    with pytest.raises(SessionNotFoundError, match="does-not-exist"):
        await agent.run("hi", session_id="does-not-exist")


@pytest.mark.asyncio
async def test_create_missing_session_error_rejects_unknown_id() -> None:
    # Arrange: error mode.
    agent = Agent.create(
        _config(), ScriptedProvider([Turn.text("x")]), missing_session="error"
    )
    # Act/Assert: unknown explicit id raises before anything is created.
    with pytest.raises(SessionNotFoundError, match="does-not-exist"):
        await agent.run("hi", session_id="does-not-exist")


def test_create_compaction_and_ports_compactor_conflict() -> None:
    # Arrange: both compaction paths at once.
    from novakit.compaction.compactor import DefaultCompactor
    from novakit.compaction.store import MemoryCompactionStore

    manual = DefaultCompactor(
        model="m",
        provider="",
        store=MemoryCompactionStore(InMemorySession()),
        config=CompactionConfig(),
    )
    # Act/Assert: the __init__ mutual-exclusion check still fires.
    with pytest.raises(ValueError, match="mutually exclusive"):
        Agent.create(
            _config(),
            ScriptedProvider([Turn.text("x")]),
            compaction=CompactionConfig(),
            ports=AgentPorts(compactor=manual),
        )


@pytest.mark.asyncio
async def test_create_approval_handler_auto_approves() -> None:
    # Arrange: approval-gated tool plus an auto-approve handler.
    @tool(name="create_demo", description="Gated demo.", requires_approval=True)
    async def create_demo() -> ToolResult:
        """Run after approval."""
        return ToolResult(content="ran")

    registry = ToolRegistry()
    registry.register(create_demo)

    async def approve(request: object) -> bool:
        return True

    agent = Agent.create(
        _config(),
        ScriptedProvider([Turn.tool_call("create_demo", {}), Turn.text("done")]),
        tools=registry,
        approval_handler=approve,  # type: ignore[arg-type]
    )
    # Act.
    result = await agent.run("go")
    for _ in range(100):
        if not agent._approval_tasks:
            break
        await asyncio.sleep(0)
    # Assert: the tool really ran and the turn completed.
    assert result.text == "done"
    assert result.tool_calls[0].name == "create_demo"
    assert result.tool_calls[0].success is True


def test_create_subclass_returns_subclass() -> None:
    # Arrange: trivial subclass with no custom __init__.
    class MyAgent(Agent):
        pass

    # Act.
    agent = MyAgent.create(_config(), ScriptedProvider([Turn.text("x")]))
    # Assert.
    assert isinstance(agent, MyAgent)


@pytest.mark.asyncio
async def test_create_matches_options_construction() -> None:
    # Arrange: same parts via create() and via AgentOptions.
    provider_a = ScriptedProvider([Turn.text("ok")])
    provider_b = ScriptedProvider([Turn.text("ok")])
    via_create = Agent.create(_config(), provider_a, system_prompt="sp", agent_key="k")
    via_options = Agent(
        _config(),
        provider_b,
        options=AgentOptions(system_prompt="sp", agent_key="k"),
    )
    # Act.
    result_a = await via_create.run("hi")
    result_b = await via_options.run("hi")
    # Assert: spot-check equivalence on key and model-facing messages.
    assert result_a.text == result_b.text == "ok"
    assert via_create.agent_key == via_options.agent_key == "k"
    assert str(provider_a.requests[0].messages) == str(provider_b.requests[0].messages)

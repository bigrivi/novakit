"""make_task_tools: submit/get/wait/cancel, plus one agent round-trip."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping

import pytest

from novakit.agent import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.llm.provider import ToolResult
from novakit.session import InMemorySession
from novakit.tasks import (
    BackgroundTaskManager,
    TaskExecutionContext,
    TaskExecutionResult,
    TaskExecutor,
    make_task_tools,
)
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolContext, ToolRegistry


class EchoExecutor(TaskExecutor):
    """Complete immediately with the uppercased input."""

    kind = "echo"

    async def execute(
        self,
        arguments: Mapping[str, object],
        context: TaskExecutionContext,
    ) -> TaskExecutionResult:
        return TaskExecutionResult(success=True, result=str(arguments.get("text", "")))


class GateExecutor(TaskExecutor):
    """Stay running until the test releases the gate."""

    kind = "gate"

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def execute(
        self,
        arguments: Mapping[str, object],
        context: TaskExecutionContext,
    ) -> TaskExecutionResult:
        await self.release.wait()
        return TaskExecutionResult(success=True, result="released")


def _context(session_id: str = "s1") -> ToolContext:
    provider = ScriptedProvider([])
    return ToolContext(llm=provider, model="m", provider="p", session_id=session_id)


def _by_name(manager: BackgroundTaskManager) -> dict:
    return {func.__name__: func for func in make_task_tools(manager)}


@pytest.mark.asyncio
async def test_task_tools_happy_path() -> None:
    manager = BackgroundTaskManager()
    manager.register_executor(EchoExecutor())
    tools = _by_name(manager)
    try:
        submitted = await tools["task_submit"](
            kind="echo", arguments={"text": "hi"}, turn_context=_context()
        )
        assert submitted.success and "task_id" in submitted.content

        task_id = json.loads(submitted.content.split("\n", 1)[1])["task_id"]
        waited = await tools["task_wait"](task_id, turn_context=_context())
        assert waited.success
        assert json.loads(waited.content)["result"] == "hi"

        gotten = await tools["task_get"](task_id, turn_context=_context())
        assert gotten.success
        assert json.loads(gotten.content)["status"] == "succeeded"

        cancelled = await tools["task_cancel"](task_id, turn_context=_context())
        assert cancelled.success and "not active" in cancelled.content
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_tools_record_shape_trims_output() -> None:
    manager = BackgroundTaskManager()
    manager.register_executor(EchoExecutor())
    tools = _by_name(manager)
    try:
        submitted = await tools["task_submit"](
            kind="echo", arguments={"text": "x"}, turn_context=_context()
        )
        payload = json.loads(submitted.content.split("\n", 1)[1])
        assert set(payload) == {
            "task_id",
            "kind",
            "status",
            "result",
            "error",
            "progress",
            "label",
        }
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_tools_require_session_context() -> None:
    manager = BackgroundTaskManager()
    manager.register_executor(EchoExecutor())
    tools = _by_name(manager)
    try:
        for call in (
            tools["task_submit"](kind="echo", arguments={}),
            tools["task_get"]("tid"),
            tools["task_wait"]("tid"),
            tools["task_cancel"]("tid"),
        ):
            result = await call
            assert isinstance(result, ToolResult) and not result.success
            assert "No session context available" in result.content
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_submit_unknown_kind_fails() -> None:
    manager = BackgroundTaskManager()
    tools = _by_name(manager)
    try:
        result = await tools["task_submit"](
            kind="missing", arguments={}, turn_context=_context()
        )
        assert not result.success and "missing" in result.content
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_get_wait_unknown_task_fail() -> None:
    manager = BackgroundTaskManager()
    tools = _by_name(manager)
    try:
        gotten = await tools["task_get"]("nope", turn_context=_context())
        assert not gotten.success and "nope" in gotten.content
        waited = await tools["task_wait"]("nope", turn_context=_context())
        assert not waited.success and "nope" in waited.content
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_wait_reports_still_running() -> None:
    manager = BackgroundTaskManager()
    gate = GateExecutor()
    manager.register_executor(gate)
    tools = _by_name(manager)
    try:
        submitted = await tools["task_submit"](
            kind="gate", arguments={}, turn_context=_context()
        )
        task_id = json.loads(submitted.content.split("\n", 1)[1])["task_id"]
        waited = await tools["task_wait"](task_id, timeout=0, turn_context=_context())
        assert waited.success and "still running" in waited.content
        gate.release.set()
        done = await tools["task_wait"](task_id, turn_context=_context())
        assert json.loads(done.content)["status"] == "succeeded"
    finally:
        gate.release.set()
        await manager.shutdown()


@pytest.mark.asyncio
async def test_task_tools_agent_round_trip() -> None:
    manager = BackgroundTaskManager()
    manager.register_executor(EchoExecutor())
    registry = ToolRegistry()
    for func in make_task_tools(manager):
        registry.register(func)
    sessions = InMemorySession()
    try:
        submitter = Agent(
            AgentConfig(model="test", max_iterations=4),
            ScriptedProvider(
                [
                    Turn.tool_call(
                        "task_submit", {"kind": "echo", "arguments": {"text": "hi"}}
                    ),
                    Turn.text("submitted"),
                ]
            ),
            options=AgentOptions(tools=registry, session=sessions),
        )
        first = [frame async for frame in submitter.chat_stream("run echo")]
        assert first[-1][0] is AgentEvent.DONE
        current = sessions.get_current_session()
        assert current is not None
        session_id = current.id
        tool_texts = [
            message.content
            for message in await submitter.session.get_messages()
            if message.role == "tool"
        ]
        assert tool_texts and "task_id" in tool_texts[0]
        task_id = json.loads(tool_texts[0].split("\n", 1)[1])["task_id"]

        waiter = Agent(
            AgentConfig(model="test", max_iterations=4),
            ScriptedProvider(
                [
                    Turn.tool_call("task_wait", {"task_id": task_id}),
                    Turn.text("done"),
                ]
            ),
            options=AgentOptions(tools=registry, session=sessions),
        )
        frames = [
            frame
            async for frame in waiter.chat_stream("check it", session_id=session_id)
        ]
        assert frames[-1][0] is AgentEvent.DONE
        assert frames[-1][1]["content"] == "done"
        waited_texts = [
            message.content
            for message in await waiter.session.get_messages()
            if message.role == "tool"
        ]
        assert waited_texts and json.loads(waited_texts[-1])["status"] == "succeeded"
    finally:
        await manager.shutdown()

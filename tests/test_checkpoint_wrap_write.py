"""CheckpointStore.wrap_write_tool: sync/async/error/no-path/recorder cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from novakit.agent import Agent, AgentConfig, AgentOptions, AgentPorts
from novakit.checkpoints import CheckpointStore
from novakit.events import AgentEvent
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


def test_wrap_write_tool_sync_records_pre_image(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    target = tmp_path / "workspace" / "a.txt"
    target.parent.mkdir(parents=True)
    target.write_text("original\n", encoding="utf-8")
    store.begin_turn("s1", "msg-1", "edit", str(target.parent))

    def write_file(path: str, text: str) -> str:
        Path(path).write_text(text, encoding="utf-8")
        return "ok"

    wrapped = store.wrap_write_tool(write_file)
    assert wrapped.__name__ == "write_file"

    import asyncio

    assert asyncio.run(wrapped(str(target), text="edited\n")) == "ok"
    report = store.restore_files("s1", "msg-1")
    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "original\n"


@pytest.mark.asyncio
async def test_wrap_write_tool_async_and_positional_path(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "b.txt"
    target.write_text("before\n", encoding="utf-8")
    store.begin_turn("s1", "msg-1", "edit", str(workspace))

    async def append_text(path: str, text: str) -> str:
        current = Path(path).read_text(encoding="utf-8")
        Path(path).write_text(current + text, encoding="utf-8")
        return "appended"

    wrapped = store.wrap_write_tool(append_text)
    assert await wrapped(str(target), "more\n") == "appended"
    report = store.restore_files("s1", "msg-1")
    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "before\n"


@pytest.mark.asyncio
async def test_wrap_write_tool_records_before_reraise(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "c.txt"
    target.write_text("before\n", encoding="utf-8")
    store.begin_turn("s1", "msg-1", "edit", str(workspace))

    async def fail_after_write(file_path: str) -> str:
        Path(file_path).write_text("changed\n", encoding="utf-8")
        raise RuntimeError("boom")

    wrapped = store.wrap_write_tool(fail_after_write)
    with pytest.raises(RuntimeError, match="boom"):
        await wrapped(file_path=str(target))
    report = store.restore_files("s1", "msg-1")
    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "before\n"


@pytest.mark.asyncio
async def test_wrap_write_tool_without_path_runs_unrecorded(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    store.begin_turn("s1", "msg-1", "edit", str(tmp_path))

    async def ping(message: str) -> str:
        return f"pong:{message}"

    wrapped = store.wrap_write_tool(ping)
    assert await wrapped(message="hi") == "pong:hi"
    assert store.list_checkpoints("s1") == []


@pytest.mark.asyncio
async def test_wrap_write_tool_without_recorder_is_noop(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    target = tmp_path / "d.txt"

    def write_file(path: str, text: str) -> str:
        Path(path).write_text(text, encoding="utf-8")
        return "ok"

    wrapped = store.wrap_write_tool(write_file)
    assert await wrapped(str(target), text="new\n") == "ok"
    assert target.read_text(encoding="utf-8") == "new\n"


@pytest.mark.asyncio
async def test_wrap_write_tool_unreadable_file_warns_and_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store.begin_turn("s1", "msg-1", "edit", str(workspace))

    def touch_only(path: str) -> str:
        return "ok"

    wrapped = store.wrap_write_tool(touch_only)
    with caplog.at_level("WARNING", logger="novakit.checkpoints"):
        assert await wrapped(str(workspace)) == "ok"
    assert "snapshot read failed" in caplog.text
    assert len(store.list_checkpoints("s1")) == 1


@pytest.mark.asyncio
async def test_wrap_write_tool_sync_returning_awaitable(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "e.txt"
    store.begin_turn("s1", "msg-1", "edit", str(workspace))

    def write_deferred(path: str) -> object:
        async def _inner() -> str:
            Path(path).write_text("late\n", encoding="utf-8")
            return "late-ok"

        return _inner()

    wrapped = store.wrap_write_tool(write_deferred)
    assert await wrapped(str(target)) == "late-ok"
    report = store.restore_files("s1", "msg-1")
    assert report.deleted == [str(target)]


def test_wrap_write_tool_uninspectable_callable(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")

    wrapped = store.wrap_write_tool(object())  # type: ignore[arg-type]
    assert wrapped.__name__ == "wrapper"

    namespace: dict = {}
    exec(
        "from __future__ import annotations\n"
        "def odd(x: Missing) -> Missing:\n"
        "    return x\n",
        namespace,
    )
    odd_wrapped = store.wrap_write_tool(namespace["odd"])
    assert odd_wrapped.__name__ == "odd"


def test_wrap_write_tool_schema_matches_original(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")

    @tool()
    def write_plain(path: str, text: str = "") -> str:
        """Write text to a file.

        Args:
            path: Target file path.
            text: Content to write.
        """
        return "ok"

    def write_same(path: str, text: str = "") -> str:
        """Write text to a file.

        Args:
            path: Target file path.
            text: Content to write.
        """
        return "ok"

    registry = ToolRegistry()
    registry.register(write_plain)
    registry.register(tool(name="write_wrapped")(store.wrap_write_tool(write_same)))

    assert (
        registry.get("write_wrapped").params_schema
        == registry.get("write_plain").params_schema
    )


@pytest.mark.asyncio
async def test_wrap_write_tool_agent_round_trip(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "note.txt"
    target.write_text("original\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "checkpoints")

    def write_file(path: str, text: str) -> str:
        Path(path).write_text(text, encoding="utf-8")
        return "wrote file"

    registry = ToolRegistry()
    registry.register(tool()(store.wrap_write_tool(write_file)))
    provider = ScriptedProvider(
        [
            Turn.tool_call("write_file", {"path": str(target), "text": "edited\n"}),
            Turn.text("done"),
        ]
    )
    agent = Agent(
        AgentConfig(model="test", max_iterations=4),
        provider,
        options=AgentOptions(
            tools=registry, ports=AgentPorts(begin_turn=store.begin_turn)
        ),
    )

    frames = [
        frame
        async for frame in agent.chat_stream(
            "update the note", workspace_dir=str(workspace)
        )
    ]

    assert frames[-1][0] is AgentEvent.DONE
    assert target.read_text(encoding="utf-8") == "edited\n"
    current = agent.session.get_current_session()
    assert current is not None
    summaries = store.list_checkpoints(current.id)
    assert len(summaries) == 1
    report = store.restore_files(current.id, summaries[0].checkpoint_id)
    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "original\n"

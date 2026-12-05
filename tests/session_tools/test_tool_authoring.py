"""D3: tool authoring — schema inference, validation, timeout, approval."""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Annotated, Literal, Optional

import pytest

from novakit.agent.tool_invoker import ToolInvoker
from novakit.events import AgentEvent
from novakit.llm import FakerLLMProvider, ToolCall
from novakit.session import InMemorySession
from novakit.tools import DefaultToolBehavior, ToolRegistry
from novakit.tools.registry import ToolDefinitionError
from novakit.tools.registry import tool as tool_decorator


async def _make_invoker(registry: ToolRegistry) -> ToolInvoker:
    session = InMemorySession()
    await session.create_session()

    async def emit(event: AgentEvent, data: object = None) -> None:
        return None

    async def stop() -> dict | None:
        return None

    return ToolInvoker(
        registry=registry,
        session=session,
        approval=None,
        guardrails=None,
        llm=FakerLLMProvider(seed=1),
        model="fake",
        provider="test",
        abort_event=asyncio.Event(),
        emit=emit,
        emit_approval=emit,
        stop_if_aborted=stop,
    )


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


def test_infer_scalar_types_defaults_required() -> None:
    @tool_decorator(description="d")
    def _f(name: str, count: int, ratio: float, flag: bool, opt: str = "x") -> str:
        """Do it.

        Args:
            name: The name.
            count: The count.
        """
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert schema["properties"]["name"] == {
        "type": "string",
        "description": "The name.",
    }
    assert schema["properties"]["count"] == {
        "type": "integer",
        "description": "The count.",
    }
    assert schema["properties"]["ratio"] == {"type": "number"}
    assert schema["properties"]["flag"] == {"type": "boolean"}
    assert set(schema["required"]) == {"name", "count", "ratio", "flag"}


def test_infer_containers_optional_literal_enum_annotated() -> None:
    @tool_decorator(description="d")
    def _f(
        tags: list[int],
        mapping: dict[str, int],
        maybe: Optional[str],  # noqa: UP045 - intentionally covers Optional[...]
        mode: Literal["a", "b"],
        color: _Color,
        note: Annotated[str, "a note"],
    ) -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    props = reg.get(_f.__name__).params_schema["properties"]  # type: ignore[union-attr]
    assert props["tags"] == {"type": "array", "items": {"type": "integer"}}
    assert props["mapping"] == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }
    assert props["maybe"] == {"type": ["string", "null"]}
    assert props["mode"] == {"enum": ["a", "b"]}
    assert props["color"] == {"enum": ["red", "blue"]}
    assert props["note"] == {"type": "string", "description": "a note"}


def test_unannotated_param_becomes_string() -> None:
    @tool_decorator(description="d")
    def _f(x) -> str:  # type: ignore[no-untyped-def]
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert schema["properties"]["x"] == {"type": "string"}
    assert schema["required"] == ["x"]


def test_injected_params_excluded_from_schema() -> None:
    @tool_decorator(description="d")
    def _f(query: str, turn_context=None, session_id: str = "") -> str:  # type: ignore[no-untyped-def]
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert set(schema["properties"]) == {"query"}


def test_explicit_parameters_win_over_inference() -> None:
    explicit = {"properties": {"a": {"type": "string"}}, "required": ["a"]}

    @tool_decorator(description="d", parameters=explicit)
    def _f(a: int, b: int) -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    assert reg.get(_f.__name__).params_schema == explicit  # type: ignore[union-attr]


def test_no_non_injected_params_gives_empty_schema() -> None:
    @tool_decorator(description="d")
    def _f() -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    assert reg.get(_f.__name__).params_schema == {}  # type: ignore[union-attr]


def test_unsupported_annotation_raises() -> None:
    with pytest.raises(ToolDefinitionError) as exc_info:

        @tool_decorator(description="d")
        def _f(x: tuple[int, ...]) -> str:
            """F."""
            return "ok"

    assert "_f" in str(exc_info.value) and "x" in str(exc_info.value)


def test_unresolvable_annotation_raises() -> None:
    with pytest.raises(ToolDefinitionError):

        @tool_decorator(description="d")
        def _g(x: NotDefinedAnywhere) -> str:  # type: ignore[valid-type]  # noqa: F821
            """G."""
            return "ok"


def test_tool_definition_error_exported() -> None:
    import novakit.tools as tools_pkg

    assert tools_pkg.ToolDefinitionError is ToolDefinitionError


@pytest.mark.asyncio
async def test_missing_required_arg_rejected() -> None:
    @tool_decorator(description="d")
    def _f(a: str, b: int = 1) -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    invoker = await _make_invoker(reg)
    call = ToolCall(id="c1", name=_f.__name__, arguments="{}")
    result = await invoker.execute(call, {})
    assert result.success is False
    assert result.content == "Missing required argument(s): a"
    assert result.error == "Missing required argument(s): a"


@pytest.mark.asyncio
async def test_unknown_args_filtered() -> None:
    seen: dict = {}

    def _f(a: str) -> str:
        seen.update(a=a)
        return "ok"

    reg = ToolRegistry()
    reg.register_direct("f", "d", _f, {"properties": {"a": {}}, "required": ["a"]})
    invoker = await _make_invoker(reg)
    result = await invoker.execute(
        ToolCall(id="c1", name="f", arguments="{}"), {"a": "hi", "bogus": 1}
    )
    assert result.success is True
    assert seen == {"a": "hi"}


@pytest.mark.asyncio
async def test_unknown_args_kept_with_kwargs() -> None:
    def _f(a: str, **rest: object) -> str:
        return f"ok {sorted(rest)}"

    reg = ToolRegistry()
    reg.register_direct("f", "d", _f, {"properties": {"a": {}}, "required": ["a"]})
    invoker = await _make_invoker(reg)
    result = await invoker.execute(
        ToolCall(id="c1", name="f", arguments="{}"), {"a": "hi", "extra": 1}
    )
    assert result.success is True
    assert result.content == "ok ['extra']"


@pytest.mark.asyncio
async def test_timeout_returns_failure() -> None:
    async def _slow(wait: float = 5.0) -> str:
        await asyncio.sleep(wait)
        return "done"

    reg = ToolRegistry()
    reg.register_direct(
        "slow", "d", _slow, {"properties": {}, "required": []}, timeout=0.05
    )
    got = reg.get("slow")
    assert got is not None and got.timeout_seconds == 0.05
    invoker = await _make_invoker(reg)
    result = await invoker.execute(ToolCall(id="c1", name="slow", arguments="{}"), {})
    assert result.success is False
    assert result.content == "Tool timed out after 0.05s"
    assert result.error == "Tool timed out after 0.05s"


@pytest.mark.asyncio
async def test_timeout_decorator_and_terminal_pairing() -> None:
    @tool_decorator(description="d", timeout=0.05)
    async def _slow2() -> str:
        """S."""
        await asyncio.sleep(5)
        return "done"

    reg = ToolRegistry()
    reg.register(_slow2)
    assert reg.get(_slow2.__name__).timeout_seconds == 0.05  # type: ignore[union-attr]
    invoker = await _make_invoker(reg)
    frames = [
        frame
        async for frame in invoker.run(
            [ToolCall(id="c1", name=_slow2.__name__, arguments="{}")]
        )
    ]
    kinds = [event for event, _ in frames]
    assert AgentEvent.TOOL_CALL in kinds and AgentEvent.TOOL_RESULT in kinds
    payload = next(data for event, data in frames if event is AgentEvent.TOOL_RESULT)
    assert payload["result"].success is False
    assert "timed out" in payload["result"].content


@pytest.mark.asyncio
async def test_requires_approval_attaches_behavior() -> None:
    @tool_decorator(description="d", requires_approval=True)
    def _f(a: str = "x") -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    assert reg.has_behavior(_f.__name__) is True
    from novakit.tools import ApprovalRequiredBehavior

    assert isinstance(reg.behavior_for(_f.__name__), ApprovalRequiredBehavior)


@pytest.mark.asyncio
async def test_requires_approval_no_manager_refuses() -> None:
    @tool_decorator(description="d", requires_approval=True)
    def _f(a: str = "x") -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    invoker = await _make_invoker(reg)
    frames = [
        frame
        async for frame in invoker.run(
            [ToolCall(id="c1", name=_f.__name__, arguments="{}")]
        )
    ]
    kinds = [event for event, _ in frames]
    assert AgentEvent.APPROVAL_REQUIRED in kinds
    assert AgentEvent.APPROVAL_RESULT in kinds
    payload = next(data for event, data in frames if event is AgentEvent.TOOL_RESULT)
    assert payload["result"].success is False


@pytest.mark.asyncio
async def test_explicit_behavior_wins_over_approval_default() -> None:
    @tool_decorator(description="d", requires_approval=True)
    def _f(a: str = "x") -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    custom = DefaultToolBehavior()
    reg.set_behavior(_f.__name__, custom)
    assert reg.behavior_for(_f.__name__) is custom
    invoker = await _make_invoker(reg)
    result = await invoker.execute(
        ToolCall(id="c1", name=_f.__name__, arguments="{}"), {}
    )
    assert result.success is True


def test_args_section_ends_on_dedent() -> None:
    @tool_decorator(description="d")
    def _f(name: str) -> str:
        """Do.

            Args:
                name: The name.
        trailing: ignored
        """
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert set(schema["properties"]) == {"name"}


def test_multiline_description_and_stray_line() -> None:
    @tool_decorator(description="d")
    def _f(name: str, other: str) -> str:
        """Do.

        Args:
            name: The first line
                continued on the next line.
            stray words without colon
            other: Second.
        """
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    props = reg.get(_f.__name__).params_schema["properties"]  # type: ignore[union-attr]
    assert props["name"] == {
        "type": "string",
        "description": "The first line continued on the next line.",
    }
    assert props["other"] == {"type": "string", "description": "Second."}


def test_none_annotation_maps_to_null() -> None:
    @tool_decorator(description="d")
    def _f(x: None) -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert schema["properties"]["x"] == {"type": "null"}
    assert schema["required"] == ["x"]


def test_non_str_dict_key_raises() -> None:
    with pytest.raises(ToolDefinitionError) as exc_info:

        @tool_decorator(description="d")
        def _f(x: dict[int, str]) -> str:
            """F."""
            return "ok"

    assert "_f" in str(exc_info.value) and "x" in str(exc_info.value)


def test_non_optional_union_raises() -> None:
    with pytest.raises(ToolDefinitionError) as exc_info:

        @tool_decorator(description="d")
        def _f(x: str | int) -> str:
            """F."""
            return "ok"

    assert "_f" in str(exc_info.value) and "x" in str(exc_info.value)


def test_infer_signature_failure_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from novakit.tools import registry as registry_module

    def _f(a: str) -> str:
        return "ok"

    def _boom(*args: object, **kwargs: object) -> object:
        raise ValueError("no signature")

    monkeypatch.setattr(registry_module.inspect, "signature", _boom)
    with pytest.raises(ToolDefinitionError):
        registry_module._infer_params_schema(_f)


def test_var_positional_and_keyword_excluded() -> None:
    @tool_decorator(description="d")
    def _f(a: str, *args: int, **kwargs: str) -> str:
        """F."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_f)
    schema = reg.get(_f.__name__).params_schema  # type: ignore[union-attr]
    assert set(schema["properties"]) == {"a"}


def test_infer_empty_schema_direct_call() -> None:
    from novakit.tools import registry as registry_module

    def _f(turn_context=None, session_id: str = "") -> str:  # type: ignore[no-untyped-def]
        return "ok"

    assert registry_module._infer_params_schema(_f) == {}


def test_register_direct_requires_approval_binds_behavior() -> None:
    def _f(a: str = "x") -> str:
        return "ok"

    reg = ToolRegistry()
    reg.register_direct(
        "g",
        "d",
        _f,
        {"properties": {"a": {}}, "required": []},
        requires_approval=True,
    )
    assert reg.has_behavior("g") is True
    from novakit.tools import ApprovalRequiredBehavior

    assert isinstance(reg.behavior_for("g"), ApprovalRequiredBehavior)


@pytest.mark.asyncio
async def test_approval_behavior_requests_then_remembers() -> None:
    from novakit.tools import ApprovalRequiredBehavior, InMemoryApprovalManager
    from novakit.tools.behavior import TurnContext

    behavior = ApprovalRequiredBehavior(tool_name="deploy")
    manager = InMemoryApprovalManager()
    ctx = TurnContext(approval_manager=manager, session_id="s1")
    first = await behavior.before_execute({}, ctx)
    assert first.allowed is True
    assert first.approval_request is not None
    assert first.approval_request["command"] == "run deploy"
    assert manager.resolve(first.approval_request["id"], True, remember=True) is True
    second = await behavior.before_execute({}, ctx)
    assert second.allowed is True
    assert second.approval_request is None


@pytest.mark.asyncio
async def test_execute_sync_returning_awaitable() -> None:
    def _f(a: str = "x") -> object:
        async def _inner() -> str:
            return f"got {a}"

        return _inner()

    reg = ToolRegistry()
    reg.register_direct(
        "f", "d", _f, {"properties": {"a": {"type": "string"}}, "required": []}
    )
    invoker = await _make_invoker(reg)
    result = await invoker.execute(
        ToolCall(id="c1", name="f", arguments="{}"), {"a": "hi"}
    )
    assert result.success is True
    assert result.content == "got hi"


@pytest.mark.asyncio
async def test_drop_unknown_arguments_signature_failure_keeps_args() -> None:
    from novakit.tools.registry import Tool as _Tool

    reg = ToolRegistry()
    reg.register_direct("ok", "d", lambda: "ok", {})
    invoker = await _make_invoker(reg)
    bad = _Tool(name="bad", description="d", func=42)  # type: ignore[arg-type]
    args = {"a": 1}
    invoker._drop_unknown_arguments(bad, args)
    assert args == {"a": 1}


@pytest.mark.asyncio
async def test_execute_long_arguments_truncate() -> None:
    def _f(a: str = "") -> str:
        return "ok"

    reg = ToolRegistry()
    reg.register_direct(
        "f", "d", _f, {"properties": {"a": {"type": "string"}}, "required": []}
    )
    invoker = await _make_invoker(reg)
    result = await invoker.execute(
        ToolCall(id="c1", name="f", arguments="{}"), {"a": "x" * 500}
    )
    assert result.success is True

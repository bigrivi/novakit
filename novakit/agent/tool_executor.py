"""Single tool-call execution: validation, injection, invocation, guardrails."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable

from novakit.agent.tool_call import (
    PREVIEW_CHARS,
    drop_unknown_arguments,
    id_of,
    name_of,
    normalize_tool_result,
    truncate,
)
from novakit.agent.tool_guardrails import GuardrailAction, ToolGuardrails
from novakit.llm import LLMProvider, ToolCall, ToolResult
from novakit.session.protocol import SessionProtocol
from novakit.tools.registry import Tool, ToolRegistry

log = logging.getLogger(__name__)


class ToolCallExecutor:
    """Run one registered tool call and convert failures into failed results."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        guardrails: ToolGuardrails,
        session: SessionProtocol,
        llm: LLMProvider,
        model: str,
        provider: str,
        tool_schemas: list[dict] | None,
        invoke_nested: Callable[..., Awaitable[ToolResult]],
    ) -> None:
        """Bind the runtime handles one call needs.

        Args:
            registry: Tool lookup and schema source.
            guardrails: Repetition monitor updated on every call.
            session: Session supplying ids injected into tool context.
            llm: LLM handle forwarded through ``ToolContext``.
            model: Model name forwarded to tools.
            provider: Provider key forwarded to tools.
            tool_schemas: Tool schemas forwarded to tools.
            invoke_nested: Callback for nested tool calls from tools.
        """
        self._registry = registry
        self._guardrails = guardrails
        self._session = session
        self._llm = llm
        self._model = model
        self._provider = provider
        self._tool_schemas = tool_schemas
        self._invoke_nested = invoke_nested

    async def execute(
        self,
        tool_call: ToolCall,
        arguments: dict,
        approval_request_id: str = "",
    ) -> ToolResult:
        """Run one tool call and convert failures into a failed result.

        Args:
            tool_call: Call requested by the model.
            arguments: Parsed arguments passed to the tool function.
            approval_request_id: Approval request that authorized the call.

        Returns:
            The tool result, never raising for tool-level failures.
        """
        tool_name = name_of(tool_call)
        log.info("Executing tool: %s", tool_name)
        registered_tool = self._registry.get(tool_call.name)
        if not registered_tool:
            log.warning("Tool not found: %s", tool_call.name)
            return ToolResult(success=False, content=f"Unknown tool: {tool_call.name}")
        required = registered_tool.params_schema.get("required", []) or []
        missing = [name for name in required if name not in arguments]
        if missing:
            message = f"Missing required argument(s): {', '.join(missing)}"
            log.warning("Tool %s missing arguments: %s", tool_name, message)
            self._guardrails.observe(tool_name, arguments, False)
            return ToolResult(success=False, content=message, error=message)
        try:
            log.debug(
                "Tool %s arguments: %s", tool_name, truncate(arguments, PREVIEW_CHARS)
            )
            self.inject_implicit_arguments(registered_tool, arguments, id_of(tool_call))
            drop_unknown_arguments(registered_tool, arguments)
            started = time.monotonic()

            async def _call() -> object:
                func = registered_tool.func
                if inspect.iscoroutinefunction(func):
                    return await func(**arguments)
                raw = await asyncio.to_thread(func, **arguments)
                if inspect.isawaitable(raw):
                    return await raw
                return raw

            timeout = registered_tool.timeout_seconds
            try:
                if timeout is not None:
                    raw_result = await asyncio.wait_for(_call(), timeout)
                else:
                    raw_result = await _call()
            except TimeoutError:
                message = f"Tool timed out after {timeout}s"
                log.warning("Tool %s timed out after %ss", tool_name, timeout)
                self._guardrails.observe(tool_name, arguments, False)
                return ToolResult(success=False, content=message, error=message)
            result = normalize_tool_result(raw_result)
            elapsed = time.monotonic() - started
            log.debug(
                "Tool %s result: %s",
                tool_name,
                truncate(result.content if result.content else "empty"),
            )
            log.info(
                "Tool %s finished success=%s elapsed=%.3fs",
                tool_name,
                result.success,
                elapsed,
            )
            if (
                self._guardrails.observe(tool_name, arguments, result.success)
                == GuardrailAction.HALT
            ):
                log.warning(
                    "Guardrails halted tool loop after %s with %s",
                    tool_name,
                    truncate(arguments, PREVIEW_CHARS),
                )
                return ToolResult(
                    success=False,
                    content="You seem to be repeating the same action. Try a different approach.",
                )
            return result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.error("Tool %s error: %s", tool_name, error)
            self._guardrails.observe(tool_name, {}, False)
            return ToolResult(
                success=False, content=f"Tool error: {error}", error=str(error)
            )

    def inject_implicit_arguments(
        self, registered_tool: Tool, arguments: dict, tool_call_id: str = ""
    ) -> None:
        """Fill parameters the model is not asked to provide."""
        tool_parameters = inspect.signature(registered_tool.func).parameters
        if "turn_context" in tool_parameters:
            from novakit.tools.context import ToolContext

            current_session = self._session.get_current_session()
            session_id = (
                current_session.id
                if current_session is not None and current_session.id
                else ""
            )
            arguments["turn_context"] = ToolContext(
                llm=self._llm,
                model=self._model,
                provider=self._provider,
                tool_schemas=self._tool_schemas,
                invoke_nested=self._invoke_nested,
                tool_call_id=tool_call_id,
                session_id=session_id,
            )
        if "session_id" in tool_parameters:
            current_session = self._session.get_current_session()
            if current_session is not None and current_session.id:
                arguments["session_id"] = current_session.id

"""
Tool registry.
"""

import asyncio
import inspect
import logging
import types
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
)

if TYPE_CHECKING:
    from novakit.tools.behavior import ToolBehavior

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_tool_metadata: dict = {}

#: Parameter names filled by the runtime that never appear in the model schema.
_INJECTED_PARAMS = frozenset({"turn_context", "session_id"})


class ToolDefinitionError(TypeError):
    """A tool function cannot be turned into a model-facing definition."""


def _parse_arg_descriptions(func: Callable) -> dict[str, str]:
    """Extract per-argument descriptions from a Google-style docstring."""
    doc = func.__doc__ or ""
    descriptions: dict[str, str] = {}
    lines = doc.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "Args:"), None)
    if start is None:
        return descriptions
    current: str | None = None
    base_indent: int | None = None
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped:
            current = None
            continue
        indent = len(line) - len(line.lstrip())
        if base_indent is not None and indent < base_indent:
            break
        if ":" in stripped:
            name, _, desc = stripped.partition(":")
            name = name.split("(")[0].strip()
            if name.isidentifier() and (base_indent is None or indent <= base_indent):
                if base_indent is None:
                    base_indent = indent
                descriptions[name] = desc.strip()
                current = name
                continue
        if current is not None and base_indent is not None and indent > base_indent:
            descriptions[current] += " " + stripped
        else:
            current = None
    return descriptions


def _schema_for_annotation(annotation: Any, param_name: str, func_name: str) -> dict:
    """Map one resolved type annotation to a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty:
        # Lenient default: unannotated parameters are exposed as strings.
        return {"type": "string"}
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if get_origin(annotation) is Annotated:
        args = get_args(annotation)
        schema = _schema_for_annotation(args[0], param_name, func_name)
        for meta in args[1:]:
            if isinstance(meta, str) and "description" not in schema:
                schema["description"] = meta
                break
        return schema
    if get_origin(annotation) is Literal:
        return {"enum": list(get_args(annotation))}
    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        return {"enum": [m.value for m in annotation]}
    origin = get_origin(annotation)
    if origin is list or annotation is list:
        args = get_args(annotation)
        items = _schema_for_annotation(args[0], param_name, func_name) if args else {}
        return {"type": "array", "items": items}
    if origin is dict or annotation is dict:
        dict_args = get_args(annotation)
        obj_schema: dict = {"type": "object"}
        if dict_args:
            key, value = dict_args
            if key is not str:
                raise ToolDefinitionError(
                    f"tool {func_name!r} parameter {param_name!r}: "
                    f"dict keys must be str, got {key!r}"
                )
            obj_schema["additionalProperties"] = _schema_for_annotation(
                value, param_name, func_name
            )
        return obj_schema
    if origin is types.UnionType or str(origin) == "typing.Union":
        all_args = get_args(annotation)
        non_none = [a for a in all_args if a is not type(None)]
        nullable = len(non_none) != len(all_args)
        if len(non_none) != 1:
            raise ToolDefinitionError(
                f"tool {func_name!r} parameter {param_name!r}: "
                f"only Optional[...] unions are supported, got {annotation!r}"
            )
        inner_schema = _schema_for_annotation(non_none[0], param_name, func_name)
        # enum/Annotated shapes stay as-is; nullability is structural.
        if (
            nullable
            and "type" in inner_schema
            and isinstance(inner_schema["type"], str)
        ):
            inner_schema["type"] = [inner_schema["type"], "null"]
        return inner_schema
    raise ToolDefinitionError(
        f"tool {func_name!r} parameter {param_name!r}: "
        f"unsupported annotation {annotation!r}"
    )


def _infer_params_schema(func: Callable) -> dict:
    """Build a JSON Schema fragment from annotations and the docstring."""
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception as error:
        raise ToolDefinitionError(
            f"tool {getattr(func, '__name__', func)!r}: "
            f"cannot resolve type annotations ({error}); "
            "pass parameters= explicitly or fix the annotations"
        ) from error
    descriptions = _parse_arg_descriptions(func)
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as error:
        raise ToolDefinitionError(
            f"tool {getattr(func, '__name__', func)!r}: "
            f"cannot inspect signature ({error})"
        ) from error
    properties: dict[str, dict] = {}
    required: list[str] = []
    func_name = getattr(func, "__name__", repr(func))
    for name, param in sig.parameters.items():
        if name in _INJECTED_PARAMS:
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = hints.get(name, inspect.Parameter.empty)
        schema = _schema_for_annotation(annotation, name, func_name)
        if name in descriptions and "description" not in schema:
            schema["description"] = descriptions[name]
        properties[name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(name)
    if not properties:
        return {}
    return {"type": "object", "properties": properties, "required": required}


def tool(
    name: str | None = None,
    description: str = "",
    parameters: dict | None = None,
    read_only: bool = False,
    concurrent_safe: bool = True,
    timeout: float | None = None,
    requires_approval: bool = False,
) -> Callable[[F], F]:
    """Mark a function as a tool and record its registry metadata.

    Args:
        name: Registry name exposed to the model (defaults to func name).
        description: Human-readable description (falls back to func docstring).
        parameters: JSON schema fragment for the tool parameters. When omitted
            and the function declares at least one non-injected parameter,
            the schema is inferred from type annotations and the Google-style
            ``Args:`` docstring section; explicit ``parameters`` always win
            and ``register_direct`` never infers. A function whose only
            parameters are ``turn_context``/``session_id`` (or none at all)
            registers with an empty schema, which changes the schema older
            tools without ``parameters`` expose (previously empty, now real).
        read_only: Whether the tool only reads state (default False).
        concurrent_safe: Whether calls may overlap other calls in the same
            model response. The turn loop runs False calls exclusively;
            ``AgentPorts.max_tool_concurrency`` bounds overlap further.
        timeout: Seconds before execution fails with a timeout result
            (default None, meaning no timeout).
        requires_approval: Whether registering the tool also binds a generic
            approval behavior when no explicit behavior was set (default
            False; an explicit ``set_behavior`` afterwards always wins).

    Unannotated parameters are leniently exposed as ``{"type": "string"}``.
    Annotations that cannot be resolved (``from __future__ import
    annotations`` left a name unresolvable) or are unsupported fail fast
    with :class:`ToolDefinitionError` at decoration time.

    Metadata is stored both in the global ``_tool_metadata`` table (keyed by
    name, for :meth:`ToolRegistry.register_by_metadata`) and on the function
    itself as ``__novakit_tool__`` (so :meth:`ToolRegistry.register` finds it
    even when the decorator name differs from the function name).
    """

    def decorator(func: F) -> F:
        tool_name = name or func.__name__
        if parameters is not None:
            schema = parameters
        else:
            params = inspect.signature(func).parameters
            model_params = [
                p
                for n, p in params.items()
                if n not in _INJECTED_PARAMS
                and p.kind
                not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
            ]
            schema = _infer_params_schema(func) if model_params else {}
        entry = {
            "name": tool_name,
            "description": description or func.__doc__ or "",
            "parameters": schema,
            "func": func,
            "read_only": read_only,
            "concurrent_safe": concurrent_safe,
            "timeout": timeout,
            "requires_approval": requires_approval,
        }
        existing = _tool_metadata.get(tool_name)
        if existing is not None and existing.get("func") is not func:
            logger.warning(
                "tool %r already registered by a different function; overwriting",
                tool_name,
            )
        _tool_metadata[tool_name] = entry
        func.__novakit_tool__ = entry  # type: ignore[attr-defined]
        return func

    return decorator


@dataclass
class Tool:
    """Tool definition."""

    name: str
    description: str
    func: Callable
    params_schema: dict = field(default_factory=dict)
    read_only: bool = False
    # Whether calls may overlap in one response. The turn loop enforces
    # this flag; ``max_tool_concurrency`` bounds overlap additionally.
    concurrent_safe: bool = True
    # Seconds before ToolInvoker fails the execution with a timeout result.
    timeout_seconds: float | None = None
    # Whether registration binds the generic approval behavior by default.
    requires_approval: bool = False
    # Whether this tool arrived from an MCP server rather than the host's own
    # registry. It changes how the call is gated, not whether it runs: an MCP
    # tool is resolved by name alone, because the host's per-argument rules
    # infer what a call *targets* from the argument names of the built-in
    # tools, and those inferences do not transfer to an arbitrary server's
    # schema.
    from_mcp: bool = False
    # Model visibility, not execution authorization: codemode tools stay
    # host-callable via get()/call() but are hidden from get_schema().
    codemode: bool = False


class ToolRegistry:
    """Tool registry."""

    tools: dict[str, Tool]
    _behaviors: dict[str, Any]

    def __init__(self, source: "ToolRegistry | None" = None) -> None:
        if source is not None:
            self.tools = dict(source.tools)
            self._behaviors = dict(getattr(source, "_behaviors", {}))
        else:
            self.tools = {}
            self._behaviors = {}

    def register(self, func: Callable, name: str | None = None) -> None:
        """Register a tool function using decorator metadata.

        Metadata is read from the function's ``__novakit_tool__`` attribute
        first (set by the :func:`tool` decorator), falling back to the global
        ``_tool_metadata`` table. A function with neither description nor
        schema still registers, with a warning.
        """
        tool_name = name or func.__name__
        metadata = getattr(func, "__novakit_tool__", None) or _tool_metadata.get(
            tool_name, {}
        )
        description = metadata.get("description", "")
        params_schema = metadata.get("parameters", {})
        if not description and not params_schema:
            logger.warning(
                "registering tool %r with empty description and schema", tool_name
            )
        t = Tool(
            name=metadata.get("name", tool_name),
            description=description,
            func=func,
            params_schema=params_schema,
            read_only=metadata.get("read_only", False),
            concurrent_safe=metadata.get("concurrent_safe", True),
            timeout_seconds=metadata.get("timeout"),
            requires_approval=metadata.get("requires_approval", False),
        )
        self.tools[t.name] = t
        if t.requires_approval and not self.has_behavior(t.name):
            from novakit.tools.behavior import ApprovalRequiredBehavior

            self._behaviors[t.name] = ApprovalRequiredBehavior(tool_name=t.name)

    def set_behavior(self, name: str, behavior: "ToolBehavior") -> None:
        """Bind a ToolBehavior to a registered tool."""
        self._behaviors[name] = behavior

    def behavior_for(self, name: str) -> "ToolBehavior":
        """Get the ToolBehavior for *name*, or a no-op default."""
        from novakit.tools.behavior import DefaultToolBehavior

        return self._behaviors.get(name, DefaultToolBehavior())

    def has_behavior(self, name: str) -> bool:
        """Whether *name* has a behaviour bound, as opposed to the no-op default.

        ``behavior_for`` cannot answer this: it hands back a fresh
        ``DefaultToolBehavior()`` for an unbound tool, so a caller that wrapped
        "whatever behaviour this tool has" would wrap the default and discard the
        real one.
        """
        return name in self._behaviors

    def register_by_metadata(self, tool_name: str) -> bool:
        """Register a tool from global metadata.

        .. deprecated::
            Prefer an explicitly constructed ``ToolRegistry()`` with
            :meth:`register` / :meth:`register_direct`.
        """
        warnings.warn(
            "ToolRegistry.register_by_metadata() is deprecated; "
            "construct ToolRegistry() explicitly and use "
            "register()/register_direct()",
            DeprecationWarning,
            stacklevel=2,
        )
        metadata = _tool_metadata.get(tool_name)
        if not metadata:
            return False
        func = metadata.get("func")
        if not func:
            return False
        self.register(func, tool_name)
        return True

    def register_direct(
        self,
        name: str,
        description: str,
        func: Callable,
        params_schema: dict,
        from_mcp: bool = False,
        codemode: bool = False,
        read_only: bool = False,
        concurrent_safe: bool = True,
        timeout: float | None = None,
        requires_approval: bool = False,
    ) -> None:
        """Register a tool without decorator metadata.

        Args:
            name: Registry name exposed to the model.
            description: Human-readable tool description.
            func: Sync or async callable to execute.
            params_schema: JSON schema fragment for the tool parameters.
                Used as-is; unlike the decorator, no inference happens here.
            from_mcp: Whether the tool came from an MCP server.
            codemode: Hide the tool from the model schema; host execution
                via get()/call() is unaffected.
            read_only: Whether the tool only reads state (default False).
            concurrent_safe: Whether calls may overlap other calls in the
                same model response; ``max_tool_concurrency`` bounds
                overlap additionally.
            timeout: Seconds before execution fails with a timeout result
                (default None, meaning no timeout).
            requires_approval: Whether to bind the generic approval
                behavior when no explicit behavior was set (an explicit
                ``set_behavior`` afterwards always wins).
        """
        self.tools[name] = Tool(
            name=name,
            description=description,
            func=func,
            params_schema=params_schema,
            from_mcp=from_mcp,
            codemode=codemode,
            read_only=read_only,
            concurrent_safe=concurrent_safe,
            timeout_seconds=timeout,
            requires_approval=requires_approval,
        )
        if requires_approval and not self.has_behavior(name):
            from novakit.tools.behavior import ApprovalRequiredBehavior

            self._behaviors[name] = ApprovalRequiredBehavior(tool_name=name)

    def unregister(self, name: str) -> None:
        """Unregister a tool."""
        self.tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self.tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self.tools.values())

    def get_schema(self) -> list[dict]:
        """Return all tool schemas for LLM consumption."""
        schemas = []
        for tool in self.tools.values():
            if tool.codemode:
                continue
            schemas.append(
                {
                    # "name": tool.name,
                    # "description": tool.description,
                    # "parameters": self._convert_schema(tool.params_schema),
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": self._convert_schema(tool.params_schema),
                    },
                }
            )
        return schemas

    def _convert_schema(self, schema: dict) -> dict:
        """Convert a schema into OpenAI function-calling format."""
        if not schema:
            return {"type": "object", "properties": {}}

        return {
            "type": "object",
            "properties": schema.get("properties", {}),
            "required": schema.get("required", []),
        }

    async def call(self, name: str, **kwargs: object) -> dict[str, Any]:
        """Invoke a tool."""
        tool = self.get(name)
        if not tool:
            return {"success": False, "error": f"Tool {name} not found"}

        try:
            # Execute the tool function.
            if asyncio.iscoroutinefunction(tool.func):
                result = await tool.func(**kwargs)
            else:
                result = tool.func(**kwargs)

            # Normalize the result format.
            if isinstance(result, dict):
                if "success" not in result:
                    return {"success": True, "result": result}
                return result

            return {"success": True, "result": result}

        except Exception as e:
            return {"success": False, "error": str(e)}


# Global tool registry.
_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    """Get the global tool registry.

    .. deprecated::
        Prefer an explicitly constructed ``ToolRegistry()`` with
        :meth:`ToolRegistry.register` / :meth:`ToolRegistry.register_direct`.
    """
    warnings.warn(
        "get_registry() is deprecated; construct ToolRegistry() explicitly "
        "and use register()/register_direct()",
        DeprecationWarning,
        stacklevel=2,
    )
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry

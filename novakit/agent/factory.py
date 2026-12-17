"""One-line agent construction from a ``"<provider>:<model>"`` string.

Pure move from ``Agent.from_model
<novakit.agent.core.Agent.from_model>``: :func:`build_from_model` holds the
prefix parsing, provider construction, and tools/system-prompt merging, so
``core`` keeps only the classmethod shell. All validation order and
``ValueError`` texts are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from novakit.agent.config import CoreAgentConfig
from novakit.agent.types import AgentOptions
from novakit.llm import LLMProvider
from novakit.llm.factory import (
    create_provider,
    normalize_provider_name,
)
from novakit.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from novakit.agent.core import Agent
    from novakit.llm.factory import ProviderFactory


def build_from_model(
    agent_cls: type[Agent],
    model: str,
    *,
    llm: LLMProvider | None = None,
    provider_options: dict[str, Any] | None = None,
    providers: Mapping[str, ProviderFactory] | None = None,
    tools: ToolRegistry | Sequence[Callable[..., Any]] | None = None,
    system_prompt: str | None = None,
    max_iterations: int = 100,
    options: AgentOptions | None = None,
) -> Agent:
    """Build an agent from a ``"<provider>:<model>"`` string.

    The model id is everything after the first ``":"``; it may contain
    ``"/"`` but not ``":"`` (e.g. ``"ollama:llama3.1"``,
    ``"anthropic:claude-sonnet-4-5"``). Both Responses spellings
    (``openai-responses``/``openai-response``) map to the same provider.
    A custom ``"<name>:<model>"`` prefix works when *providers* maps
    that name to a factory.

    Args:
        agent_cls: Agent class (or subclass) to construct.
        model: ``"<provider>:<model>"`` or a bare model id when ``llm``
            is given.
        llm: Ready provider; skips :func:`create_provider`, so no
            environment is read.
        provider_options: Keyword arguments forwarded to
            :func:`create_provider <novakit.llm.factory.create_provider>`
            (credentials, base URL, timeouts); mutually exclusive with
            ``llm``.
        providers: Custom name-to-factory mapping forwarded to
            :func:`create_provider`; a mapped name wins over the
            built-ins and never reads the environment. A ready ``llm``
            whose ``provider_name`` names a custom provider needs no
            entry here — the prefix only has to match it.
        tools: A :class:`ToolRegistry` used as-is, or a sequence of
            ``@tool``-decorated functions registered into a fresh
            registry (duplicate names fail).
        system_prompt: Convenience prompt; mutually exclusive with
            ``options.system_prompt`` when both are non-empty.
        max_iterations: Turn-loop cap recorded on the config.
        options: Base :class:`AgentOptions`; ``system_prompt`` and
            ``tools`` merge per the rules above, the rest passes through.

    Returns:
        A constructed agent; synchronous, no network requests.

    Raises:
        ValueError: When the prefix is unknown (via
            :class:`ProviderConfigError
            <novakit.llm.factory.ProviderConfigError>`), when neither a
            prefix nor ``llm`` is given, when the prefix disagrees with
            ``llm.provider_name``, or when mutually exclusive arguments
            are combined.
    """
    if llm is not None and provider_options:
        raise ValueError(
            "Agent.from_model: pass either llm= or provider_options=, not both"
        )
    prefix: str | None = None
    bare = model
    if ":" in model:
        raw_prefix, rest = model.split(":", 1)
        prefix = raw_prefix.strip().lower()
        bare = rest.strip()
        if not prefix:
            raise ValueError(
                f"Agent.from_model: model {model!r} has an empty provider "
                "prefix before ':'"
            )
        if not bare:
            raise ValueError(
                f"Agent.from_model: model {model!r} has an empty model name "
                "after the provider prefix"
            )
    if llm is None:
        extra: Collection[str] | None = providers.keys() if providers else None
    else:
        claimed_name = (getattr(llm, "provider_name", "") or "").strip()
        extra = (
            {*(providers.keys() if providers else ()), claimed_name}
            if claimed_name
            else (providers.keys() if providers else None)
        )
    normalized = normalize_provider_name(prefix, extra=extra) if prefix else None
    if llm is None and normalized is None:
        raise ValueError(
            f"Agent.from_model: model {model!r} names no provider; use "
            "'<provider>:<model>' with one of openai, "
            "openai-responses/openai-response, anthropic, ollama, "
            "or pass a ready provider as llm="
        )
    if llm is None:
        assert normalized is not None
        forwarded = dict(provider_options or {})
        api_key = forwarded.pop("api_key", None)
        base_url = forwarded.pop("base_url", None)
        llm = create_provider(
            normalized,
            api_key=api_key,
            base_url=base_url,
            providers=providers,
            **forwarded,
        )
    else:
        claimed = getattr(llm, "provider_name", "") or ""
        if normalized is not None and claimed and normalized != claimed:
            raise ValueError(
                f"Agent.from_model: model prefix {prefix!r} (normalized "
                f"{normalized!r}) does not match llm.provider_name "
                f"{claimed!r}"
            )
    provider_name = (getattr(llm, "provider_name", "") or "") or normalized or ""
    base = options or AgentOptions()
    if tools is not None and base.tools is not None:
        raise ValueError(
            "Agent.from_model: pass tools either as tools= or via "
            "options.tools, not both"
        )
    if isinstance(tools, ToolRegistry):
        registry: ToolRegistry | None = tools
    elif tools is not None:
        registry = ToolRegistry()
        seen: set[str] = set()
        for func in tools:
            metadata = getattr(func, "__novakit_tool__", None) or {}
            tool_name = metadata.get("name", "") or getattr(func, "__name__", "")
            if not tool_name:
                raise ValueError(
                    "Agent.from_model: tool functions must be named or @tool-decorated"
                )
            if tool_name in seen:
                raise ValueError(f"Agent.from_model: duplicate tool {tool_name!r}")
            seen.add(tool_name)
            registry.register(func)
    else:
        registry = base.tools
    prompt = system_prompt or ""
    base_prompt = base.system_prompt or ""
    if prompt and base_prompt:
        raise ValueError(
            "Agent.from_model: pass system_prompt either directly or via "
            "options.system_prompt, not both"
        )
    merged = replace(base, system_prompt=prompt or base_prompt, tools=registry)
    return agent_cls(
        CoreAgentConfig(
            model=bare, provider=provider_name, max_iterations=max_iterations
        ),
        llm,
        options=merged,
    )


__all__ = ["build_from_model"]

"""Build LLM providers from a short name plus environment credentials.

Two entry points share one spelling: :func:`create_provider` builds a
provider from an explicit name, and :meth:`Agent.from_model
<novakit.agent.core.Agent.from_model>` splits a ``"<provider>:<model>"``
string and delegates here. ``"openai-responses"`` (plural) is accepted as
an alias of the canonical ``"openai-response"`` (singular, matching
:const:`PROVIDER_TYPE_OPENAI_RESPONSE <novakit.llm.provider.PROVIDER_TYPE_OPENAI_RESPONSE>`).

Both entry points accept a ``providers`` mapping of custom
name-to-factory pairs (``ProviderFactory``); a mapped name wins over the
built-ins and never reads the environment.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Mapping
from typing import Any

from novakit.llm.provider import (
    PROVIDER_TYPE_OPENAI_RESPONSE,
    LLMProvider,
)
from novakit.llm.providers.anthropic import AnthropicProvider
from novakit.llm.providers.ollama import OllamaProvider
from novakit.llm.providers.openai_chat import OpenAIProvider
from novakit.llm.providers.openai_responses import OpenAIResponsesProvider


class ProviderConfigError(ValueError):
    """A provider name or its credentials are unusable."""


#: Factory that builds an :class:`LLMProvider
#: <novakit.llm.provider.LLMProvider>` from keyword arguments. Either an
#: ``**options``-accepting callable or a provider class (called with the
#: same keywords) qualifies.
ProviderFactory = Callable[..., LLMProvider]


#: Canonical provider names accepted by :func:`create_provider`.
SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "openai",
    PROVIDER_TYPE_OPENAI_RESPONSE,
    "anthropic",
    "ollama",
)

#: Spelling shown in errors and docs; both spellings construct the same class.
PROVIDER_ALIASES: dict[str, str] = {
    "openai-responses": PROVIDER_TYPE_OPENAI_RESPONSE,
}


def _fold_name(name: str) -> str:
    """Strip, lowercase, and fold the ``openai-responses`` alias."""
    normalized = (name or "").strip().lower()
    return PROVIDER_ALIASES.get(normalized, normalized)


def _builtin_names_display() -> str:
    """Return the builtin names as shown in error messages."""
    return "openai, openai-responses/openai-response, anthropic, ollama"


def _normalize_name(name: str, *, extra: Collection[str] | None = None) -> str:
    """Return the canonical provider name for *name*.

    Args:
        name: User-supplied provider name, case-insensitive.
        extra: Additional accepted names (custom providers); each entry
            is folded like *name* before comparison.

    Returns:
        Canonical name with the ``openai-responses`` alias folded.

    Raises:
        ProviderConfigError: When the name is unknown.
    """
    normalized = _fold_name(name)
    if normalized in SUPPORTED_PROVIDERS:
        return normalized
    folded_extra = {_fold_name(item) for item in extra} if extra else set()
    if normalized in folded_extra:
        return normalized
    message = f"unknown provider {name!r}; use one of {_builtin_names_display()}"
    if extra:
        customs = ", ".join(sorted({str(item).strip() for item in extra}))
        message += f"; custom providers: {customs}"
    raise ProviderConfigError(message)


def _env(name: str) -> str | None:
    """Return ``os.environ[name]`` stripped, or None when blank/absent."""
    return os.environ.get(name, "").strip() or None


def normalize_provider_name(name: str, *, extra: Collection[str] | None = None) -> str:
    """Fold the ``openai-responses`` alias to its canonical spelling.

    Args:
        name: Provider name or prefix, case-insensitive.
        extra: Additional accepted names (custom providers); each entry
            is folded like *name* before comparison.

    Returns:
        Canonical name (``"openai-response"``, singular, for both
        Responses spellings; a custom name folded the same way).

    Raises:
        ProviderConfigError: When the name is unknown (the message lists
            *extra* names when given).
    """
    return _normalize_name(name, extra=extra)


def _normalize_providers(
    providers: Mapping[str, ProviderFactory] | None,
) -> dict[str, ProviderFactory]:
    """Fold a user factory mapping's keys the same way names are folded."""
    if not providers:
        return {}
    return {_fold_name(key): factory for key, factory in providers.items()}


def create_provider(
    name: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    providers: Mapping[str, ProviderFactory] | None = None,
    **options: Any,
) -> LLMProvider:
    """Build a provider from a short name without touching global config.

    Only the variables listed below are read, and only when the matching
    argument is None (an explicit argument, even ``""``, never reads env).
    No ``HOME``/``~/.nova`` or other files are consulted.

    A user mapping wins over the built-ins: a *providers* entry whose
    folded key equals a builtin name replaces that builtin. The mapping
    path never reads the environment; ``api_key``/``base_url`` reach the
    factory only when passed explicitly.

    Args:
        name: ``"openai"``, ``"openai-responses"`` or ``"openai-response"``
            (same class), ``"anthropic"``, or ``"ollama"`` — or a custom
            name present in *providers*.
        api_key: Cloud credential; falls back to ``OPENAI_API_KEY`` /
            ``ANTHROPIC_API_KEY``. Ignored for ``"ollama"``, which needs
            no key.
        base_url: Endpoint override; falls back to ``OPENAI_BASE_URL`` /
            ``ANTHROPIC_BASE_URL`` / ``OLLAMA_BASE_URL``.
        providers: Custom name-to-factory mapping. A factory is any
            ``**options``-accepting callable or provider class returning
            an :class:`LLMProvider`; it receives ``api_key``/``base_url``
            only when those arguments are not None, plus every entry of
            ``**options``. A factory that takes no extra parameters
            surfaces ``TypeError`` itself.
        **options: Passed through to the provider constructor (e.g.
            ``timeout_seconds``, ``request_options``,
            ``default_reasoning_effort``, ``extra_headers``, ``user_agent``,
            ``max_output_tokens``); an unknown option fails in the
            constructor with ``TypeError``.

    Returns:
        The constructed provider; synchronous, no network requests.

    Raises:
        ProviderConfigError: For an unknown name (the message lists the
            builtin names plus custom names when *providers* is given),
            or when a cloud provider still has no key (the message names
            the missing variable).
    """
    factories = _normalize_providers(providers)
    canonical = _normalize_name(name, extra=factories.keys() if factories else None)
    if canonical in factories:
        kwargs: dict[str, Any] = dict(options)
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url
        return factories[canonical](**kwargs)
    if canonical == "ollama":
        return OllamaProvider(
            base_url=base_url if base_url is not None else _env("OLLAMA_BASE_URL"),
            **options,
        )
    if canonical == "anthropic":
        resolved_key = api_key if api_key is not None else _env("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ProviderConfigError(
                "anthropic needs an API key: pass api_key= or set ANTHROPIC_API_KEY"
            )
        return AnthropicProvider(
            api_key=resolved_key,
            base_url=base_url if base_url is not None else _env("ANTHROPIC_BASE_URL"),
            **options,
        )
    resolved_key = api_key if api_key is not None else _env("OPENAI_API_KEY")
    if not resolved_key:
        raise ProviderConfigError(
            f"{canonical} needs an API key: pass api_key= or set OPENAI_API_KEY"
        )
    resolved_base = base_url if base_url is not None else _env("OPENAI_BASE_URL")
    if canonical == PROVIDER_TYPE_OPENAI_RESPONSE:
        return OpenAIResponsesProvider(
            api_key=resolved_key, base_url=resolved_base, **options
        )
    return OpenAIProvider(api_key=resolved_key, base_url=resolved_base, **options)


__all__ = [
    "PROVIDER_ALIASES",
    "SUPPORTED_PROVIDERS",
    "ProviderConfigError",
    "ProviderFactory",
    "create_provider",
    "normalize_provider_name",
]

"""D2: create_provider naming, env handling, and error surface."""

from __future__ import annotations

import pytest

from novakit.llm import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
    ProviderConfigError,
    create_provider,
    normalize_provider_name,
)

_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "OLLAMA_BASE_URL",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_normalize_folds_plural_responses() -> None:
    assert normalize_provider_name("openai-responses") == "openai-response"
    assert normalize_provider_name("openai-response") == "openai-response"
    assert normalize_provider_name("Ollama") == "ollama"


def test_dual_spelling_builds_same_class(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    first = create_provider("openai-responses")
    second = create_provider("openai-response")
    assert isinstance(first, OpenAIResponsesProvider)
    assert isinstance(second, OpenAIResponsesProvider)
    assert first.api_key == "k"


def test_openai_chat_and_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    provider = create_provider("openai")
    assert isinstance(provider, OpenAIProvider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert isinstance(create_provider("anthropic"), AnthropicProvider)


def test_ollama_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    provider = create_provider("ollama")
    assert isinstance(provider, OllamaProvider)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://x:11434")
    assert create_provider("ollama").base_url == "http://x:11434"


def test_unknown_name_lists_supported() -> None:
    with pytest.raises(ProviderConfigError, match="openai"):
        create_provider("nope")
    assert issubclass(ProviderConfigError, ValueError)


def test_missing_cloud_key_names_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        create_provider("openai")
    with pytest.raises(ProviderConfigError, match="ANTHROPIC_API_KEY"):
        create_provider("anthropic")


def test_explicit_params_skip_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://wrong")
    provider = create_provider("openai", api_key="right", base_url="http://right")
    assert isinstance(provider, OpenAIProvider)
    assert provider.api_key == "right"
    assert provider.base_url == "http://right"


def test_options_passthrough_and_unknown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = create_provider("ollama", timeout_seconds=5)
    assert provider.timeout_seconds == 5
    with pytest.raises(TypeError):
        create_provider("ollama", bogus_option=1)

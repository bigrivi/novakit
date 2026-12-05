"""Direct tests for EnvPolicy and its run_process passthrough."""

from __future__ import annotations

import dataclasses
import json
import os
import sys

import pytest

from novakit.tasks import EnvPolicy, run_process


class _Context:
    def __init__(self) -> None:
        self.output: list[str] = []

    def write_output(self, text: str) -> None:
        self.output.append(text)

    def update_progress(
        self, progress: float | None, message: str | None = None
    ) -> None:
        pass

    def set_metadata(self, key: str, value: object) -> None:
        pass


def test_env_policy_full_inherit_with_extra() -> None:
    policy = EnvPolicy(inherit=True, extra={"A": "x", "C": "3"})
    assert policy.build({"A": "1", "B": "2"}) == {"A": "x", "B": "2", "C": "3"}


def test_env_policy_allowlist_filters_parent() -> None:
    policy = EnvPolicy(inherit=True, allow=frozenset({"A"}), extra={"C": "3"})
    assert policy.build({"A": "1", "B": "2"}) == {"A": "1", "C": "3"}


def test_env_policy_no_inherit_without_allow_uses_only_extra() -> None:
    policy = EnvPolicy(inherit=False, extra={"C": "3"})
    assert policy.build({"A": "1"}) == {"C": "3"}


def test_env_policy_no_inherit_with_allow_keeps_listed_keys() -> None:
    policy = EnvPolicy(
        inherit=False, allow=frozenset({"B"}), extra={"A": "x", "C": "3"}
    )
    assert policy.build({"A": "1", "B": "2"}) == {"A": "x", "B": "2", "C": "3"}


def test_env_policy_defaults_to_no_inherit_with_path_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVAKIT_TEST_SENTINEL", "here")
    built = EnvPolicy().build()
    assert "NOVAKIT_TEST_SENTINEL" not in built
    assert EnvPolicy(inherit=False).build() == built
    if "PATH" in os.environ:
        assert built.get("PATH") == os.environ["PATH"]
    assert EnvPolicy(inherit=True).build()["NOVAKIT_TEST_SENTINEL"] == "here"


def test_env_policy_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        EnvPolicy().inherit = False  # type: ignore[misc]


@pytest.mark.asyncio
async def test_run_process_without_policy_uses_path_baseline_only(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOVAKIT_D6_PARENT", "p")
    context = _Context()
    result = await run_process(
        [sys.executable, "-c", "import os;print(os.environ.get('NOVAKIT_D6_PARENT'))"],
        cwd=str(tmp_path),
        context=context,
    )
    assert result.success is True
    assert "".join(context.output).strip() in ("None", "")


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only bare environment")
async def test_run_process_env_policy_with_environment_overlay(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOVAKIT_D6_PARENT", "p")
    script = (
        "import json,os;print(json.dumps({"
        "'a': os.environ.get('NOVAKIT_D6_A'), "
        "'b': os.environ.get('NOVAKIT_D6_B'), "
        "'x': os.environ.get('NOVAKIT_D6_X'), "
        "'parent': os.environ.get('NOVAKIT_D6_PARENT')}))"
    )
    context = _Context()
    result = await run_process(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        context=context,
        environment={"NOVAKIT_D6_B": "2", "NOVAKIT_D6_X": "explicit"},
        env_policy=EnvPolicy(
            inherit=False,
            extra={"NOVAKIT_D6_A": "1", "NOVAKIT_D6_X": "policy"},
        ),
    )
    assert result.success is True
    seen = json.loads("".join(context.output))
    assert seen == {"a": "1", "b": "2", "x": "explicit", "parent": None}

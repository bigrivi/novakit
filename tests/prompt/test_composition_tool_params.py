"""B18 regression: format_available_skills tool-name overrides."""

from __future__ import annotations

from types import SimpleNamespace

from novakit.prompt import format_available_skills


def _skills() -> list[SimpleNamespace]:
    return [SimpleNamespace(name="alpha", description="First sentence. More detail.")]


def test_default_output_is_unchanged_golden() -> None:
    assert format_available_skills(_skills()) == (
        "- alpha: First sentence\n"
        "- Descriptions above are abbreviated. Call `list_skills` for full "
        "details, or `load_skill` with the exact name once you have chosen."
    )


def test_none_list_tool_omits_list_sentence() -> None:
    rendered = format_available_skills(_skills(), list_tool=None)

    assert "list_skills" not in rendered
    assert "`load_skill`" in rendered


def test_none_load_tool_omits_load_sentence() -> None:
    rendered = format_available_skills(_skills(), load_tool=None)

    assert "load_skill" not in rendered
    assert "`list_skills`" in rendered


def test_both_none_omits_hint_sentence() -> None:
    rendered = format_available_skills(_skills(), list_tool=None, load_tool=None)

    assert rendered == "- alpha: First sentence"


def test_custom_tool_names_are_used() -> None:
    rendered = format_available_skills(
        _skills(), list_tool="skills_list", load_tool="skills_load"
    )

    assert "`skills_list`" in rendered
    assert "`skills_load`" in rendered
    assert "list_skills" not in rendered

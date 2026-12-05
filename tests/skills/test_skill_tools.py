"""make_skill_tools: list/load over a catalog, plus one agent round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from novakit.agent import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.llm.provider import ToolResult
from novakit.skills import SkillCatalog, load_skill_document, make_skill_tools
from novakit.skills.scanner import scan_skills_dir
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry


def _write_skill(root: Path, directory: str, name: str, description: str) -> None:
    skill_dir = root / directory
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        "allowed-tools: [read, grep]\n"
        "---\n\nDo the work.\n",
        encoding="utf-8",
    )


@pytest.fixture()
def catalog(tmp_path: Path) -> SkillCatalog:
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "review", "review", "Review code carefully.")
    _write_skill(skills_root, "plan", "plan", "Draft a plan.")
    filled = SkillCatalog()
    filled.replace(scan_skills_dir(skills_root))
    return filled


def test_list_skills_names_descriptions_and_tools(catalog: SkillCatalog) -> None:
    tools = {func.__name__: func for func in make_skill_tools(catalog)}

    result = tools["list_skills"]()

    assert isinstance(result, ToolResult) and result.success
    assert "- review: Review code carefully." in result.content
    assert "(tools: read, grep)" in result.content


def test_list_skills_empty_catalog() -> None:
    tools = {func.__name__: func for func in make_skill_tools(SkillCatalog())}

    result = tools["list_skills"]()

    assert not result.success or "No skills" in result.content


def test_load_skill_body_and_case_insensitive_lookup(
    catalog: SkillCatalog, tmp_path: Path
) -> None:
    tools = {func.__name__: func for func in make_skill_tools(catalog)}

    result = tools["load_skill"]("REVIEW")

    assert result.success
    assert result.content.startswith("# review\n\n")
    assert "Do the work." in result.content


def test_load_skill_unknown_names_available(catalog: SkillCatalog) -> None:
    tools = {func.__name__: func for func in make_skill_tools(catalog)}

    result = tools["load_skill"]("nope")

    assert not result.success
    assert "'nope'" in result.content
    assert "review" in result.content and "plan" in result.content


def test_load_skill_document_path_stays_inside_skills_dir(
    catalog: SkillCatalog,
) -> None:
    summary = catalog.get("review")
    assert summary is not None

    document = load_skill_document(
        Path(summary.skill_md_path), skills_dir=Path(summary.path).parent
    )

    assert document.body_content.strip() == "Do the work."


@pytest.mark.asyncio
async def test_skill_tools_agent_round_trip(catalog: SkillCatalog) -> None:
    provider = ScriptedProvider(
        [
            Turn.tool_call("list_skills", {}),
            Turn.tool_call("load_skill", {"name": "review"}),
            Turn.text("done"),
        ]
    )
    registry = ToolRegistry()
    for func in make_skill_tools(catalog):
        registry.register(func)
    agent = Agent(
        AgentConfig(model="test", max_iterations=5),
        provider,
        options=AgentOptions(tools=registry),
    )

    frames = [frame async for frame in agent.chat_stream("help me review")]

    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["content"] == "done"
    tool_texts = [
        message.content
        for message in await agent.session.get_messages()
        if message.role == "tool"
    ]
    assert any("review" in text for text in tool_texts)
    assert any(text.startswith("# review") for text in tool_texts)

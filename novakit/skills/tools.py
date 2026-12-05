"""Model-facing tools over a skill catalog (explicit opt-in).

The host builds a :class:`SkillCatalog` from a scan and calls
:func:`make_skill_tools` to get ``list_skills`` / ``load_skill`` tool
functions. Nothing registers automatically: the host registers the returned
functions on its own :class:`ToolRegistry`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from novakit.llm.provider import ToolResult
from novakit.skills.catalog import SkillCatalog
from novakit.skills.scanner import load_skill_document
from novakit.tools.registry import tool


def make_skill_tools(catalog: SkillCatalog) -> list[Callable]:
    """Build ``list_skills`` and ``load_skill`` tools over *catalog*.

    Args:
        catalog: Populated skill catalog the tools read from.

    Returns:
        Two ``@tool``-decorated functions, ``list_skills()`` and
        ``load_skill(name)``, ready for ``ToolRegistry.register``. Neither
        takes a session: skills are runtime-global, not per-session state.

    The default ``format_available_skills`` prompt text names exactly these
    two tools, so a host that registers both makes that wording true; a host
    that only wants the catalog without the tools passes ``list_tool=None``
    and ``load_tool=None`` to turn the hint off.
    """

    @tool()
    def list_skills() -> ToolResult:
        """List installed skills with one-line descriptions.

        Returns:
            One line per skill (name, first description line, allowed
            tools), or a "no skills installed" note when empty.
        """
        summaries = catalog.list()
        if not summaries:
            return ToolResult(
                content="- No skills currently installed in the runtime catalog."
            )
        lines = []
        for summary in summaries:
            first_line = (summary.description or "").strip().split("\n")[0]
            first_line = first_line.split(". ")[0].strip() or "(no description)"
            allowed = ", ".join(summary.allowed_tools) or "none"
            lines.append(f"- {summary.name}: {first_line} (tools: {allowed})")
        return ToolResult(content="\n".join(lines))

    @tool()
    def load_skill(name: str) -> ToolResult:
        """Load one skill's full instructions by name (case-insensitive).

        Args:
            name: Skill name as shown by ``list_skills``.

        Returns:
            The skill body prefixed with a ``# <name>`` header, or a
            failure naming the unknown skill and the available names.
        """
        summary = catalog.get(name)
        if summary is None:
            known = [item.name for item in catalog.list()]
            available = ", ".join(known) if known else "none installed"
            return ToolResult(
                success=False,
                content=f"Unknown skill {name!r}. Available skills: {available}.",
                error=f"Unknown skill {name!r}",
            )
        document = load_skill_document(
            Path(summary.skill_md_path),
            skills_dir=Path(summary.path).parent,
        )
        return ToolResult(content=f"# {document.name}\n\n{document.body_content}")

    return [list_skills, load_skill]


__all__ = ["make_skill_tools"]

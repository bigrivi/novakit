"""Scan runtime skill directories and parse SKILL.md frontmatter."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from novakit.skills.models import (
    SkillDocument,
    SkillScanIssue,
    SkillScanReport,
    SkillSummary,
)

log = logging.getLogger(__name__)

SKILL_FILE_NAME = "SKILL.md"
_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?P<frontmatter>.*?)(?:\r?\n)---[ \t]*(?P<trailing>\r?\n|$)",
    re.DOTALL,
)
_KEY_VALUE_RE = re.compile(r"^(?P<key>[A-Za-z][A-Za-z0-9_-]*)\s*:(?P<rest>.*)$")
_BLOCK_HEADER_RE = re.compile(r"^(?P<style>[|>])[+-]?\d?\s*(?:#.*)?$")
_WATCHED_KEYS = frozenset({"name", "description", "compatibility", "allowed-tools"})


class SkillParseError(ValueError):
    """Raised when a skill package cannot be parsed safely."""


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text


def _parse_allowed_tools(value: str) -> tuple[str, ...]:
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text:
        return ()
    items = []
    for raw_item in text.split(","):
        item = _strip_quotes(raw_item).strip()
        if item:
            items.append(item)
    return tuple(items)


def _is_within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _indent_width(line: str) -> int:
    """Return the number of leading spaces in a line."""
    return len(line) - len(line.lstrip(" "))


def _fold_block_lines(lines: list[str]) -> str:
    """Fold literal lines per YAML `>` semantics (paragraphs keep breaks)."""
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs)


def _parse_block_scalar(collected: list[str], style: str, rest: str) -> str:
    """Build a block scalar value following YAML folding/chomping rules.

    Args:
        collected: Raw follower lines (blank or indented) after the header.
        style: ">" for folded or "|" for literal.
        rest: Header text after the style character ("", "-", or "+").

    Returns:
        The scalar value with folding and chomping applied.
    """
    chomping = rest[:1] if rest[:1] in {"-", "+"} else ""
    non_blank = [line for line in collected if line.strip()]
    if not non_blank:
        return ""
    indent = min(_indent_width(line) for line in non_blank)
    prefix = " " * indent
    content = [
        ""
        if not line.strip()
        else (line[len(prefix) :] if line.startswith(prefix) else line.lstrip())
        for line in collected
    ]
    body = list(content)
    trailing_blanks = 0
    while body and not body[-1]:
        body.pop()
        trailing_blanks += 1
    text = "\n".join(body) if style == "|" else _fold_block_lines(body)
    if not text:
        return "\n" * trailing_blanks if chomping == "+" else ""
    if chomping == "-":
        return text
    if chomping == "+":
        return text + "\n" * (trailing_blanks + 1)
    return text + "\n"


def _store_value(parsed: dict[str, object], key: str, value: str) -> None:
    """Store one watched frontmatter key in the parsed mapping."""
    if key == "name":
        parsed["name"] = value or str(parsed["name"])
    elif key == "description":
        parsed["description"] = value
    elif key == "compatibility":
        parsed["compatibility"] = value
    elif key == "allowed-tools":
        parsed["allowed_tools"] = _parse_allowed_tools(value)


def _parse_frontmatter(
    raw_content: str, fallback_name: str
) -> tuple[dict[str, object], str]:
    match = _FRONTMATTER_RE.match(raw_content)
    if match is None:
        raise SkillParseError(
            "SKILL.md must start with a frontmatter block delimited by ---"
        )

    parsed: dict[str, object] = {
        "name": fallback_name,
        "description": "",
        "compatibility": "",
        "allowed_tools": (),
    }

    lines = match.group("frontmatter").splitlines()
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        index += 1
        if not line.strip() or line[:1].isspace():
            continue
        kv_match = _KEY_VALUE_RE.match(line)
        if kv_match is None:
            continue
        key = kv_match.group("key").strip().lower()
        if key not in _WATCHED_KEYS:
            continue
        rest = kv_match.group("rest").strip()
        header_match = _BLOCK_HEADER_RE.match(rest)
        if header_match is not None:
            collected: list[str] = []
            while index < total and (
                not lines[index].strip() or lines[index][:1].isspace()
            ):
                collected.append(lines[index])
                index += 1
            _store_value(
                parsed,
                key,
                _parse_block_scalar(
                    collected, header_match.group("style"), rest[1:].strip()
                ),
            )
            continue
        parts = [rest] if rest else []
        while index < total:
            follower = lines[index]
            if not follower.strip() or not follower[:1].isspace():
                break
            if _KEY_VALUE_RE.match(follower.strip()):
                break
            parts.append(follower.strip())
            index += 1
        value = " ".join(parts)
        if len(parts) == 1 and rest:
            value = _strip_quotes(value)
        _store_value(parsed, key, value)

    body_content = raw_content[match.end() :].lstrip("\r\n")
    return parsed, body_content


def load_skill_document(skill_md_path: Path, skills_dir: Path) -> SkillDocument:
    skill_path = skill_md_path.resolve()
    root = skills_dir.resolve()
    if not _is_within(root, skill_path):
        raise SkillParseError(
            f"Skill file is outside skills directory: {skill_md_path}"
        )
    if not skill_path.exists():
        raise SkillParseError(f"Skill file not found: {skill_md_path}")
    if skill_path.name != SKILL_FILE_NAME:
        raise SkillParseError(f"Unexpected skill file name: {skill_md_path}")

    raw_content = skill_path.read_text(encoding="utf-8", errors="replace")
    parsed, body_content = _parse_frontmatter(
        raw_content, fallback_name=skill_path.parent.name
    )
    return SkillDocument(
        name=str(parsed["name"]),
        description=str(parsed["description"]),
        path=str(skill_path.parent),
        skill_md_path=str(skill_path),
        compatibility=str(parsed["compatibility"]),
        allowed_tools=tuple(
            str(item)
            for item in (
                parsed["allowed_tools"]
                if isinstance(parsed["allowed_tools"], (list, tuple, set, frozenset))
                else ()
            )
        ),
        raw_content=raw_content,
        body_content=body_content,
        frontmatter=parsed,
    )


def _collect_scan(
    root: Path,
) -> tuple[list[SkillSummary], list[SkillScanIssue]]:
    """Scan skill directories, collecting summaries and skip issues."""
    summaries: list[SkillSummary] = []
    issues: list[SkillScanIssue] = []

    if not root.exists():
        return summaries, issues

    seen_names: dict[str, SkillSummary] = {}
    for child in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if child.name.startswith(".") or not child.is_dir():
            continue

        skill_md_path = child / SKILL_FILE_NAME
        if not skill_md_path.is_file():
            continue

        try:
            document = load_skill_document(skill_md_path, skills_dir=root)
        except SkillParseError as exc:
            issues.append(
                SkillScanIssue(kind="parse_error", path=str(child), reason=str(exc))
            )
            continue

        key = document.name.lower()
        kept = seen_names.get(key)
        if kept is not None:
            issues.append(
                SkillScanIssue(
                    kind="duplicate",
                    path=document.path,
                    reason=(
                        f"duplicate skill name {document.name!r}; "
                        f"already provided by {kept.path}"
                    ),
                    other_path=kept.path,
                )
            )
            continue
        summary = SkillSummary(
            name=document.name,
            description=document.description,
            path=document.path,
            skill_md_path=document.skill_md_path,
            compatibility=document.compatibility,
            allowed_tools=document.allowed_tools,
        )
        seen_names[key] = summary
        summaries.append(summary)

    return summaries, issues


def scan_skills_dir(skills_dir: Path) -> list[SkillSummary]:
    """Scan a skills directory and return usable skill summaries.

    Args:
        skills_dir: Root directory containing one subdirectory per skill.

    Returns:
        Discovered skill summaries in deterministic directory order.
        Unparseable skills and duplicate names are skipped with a warning.
    """
    summaries, issues = _collect_scan(skills_dir.resolve())
    for issue in issues:
        if issue.other_path:
            log.warning(
                "Skipping duplicate skill directory %s (%s); keeping %s",
                issue.path,
                issue.reason,
                issue.other_path,
            )
        else:
            log.warning("Skipping skill directory %s: %s", issue.path, issue.reason)
    return summaries


def scan_skills_report(skills_dir: Path) -> SkillScanReport:
    """Scan a skills directory and report summaries with diagnostics.

    Args:
        skills_dir: Root directory containing one subdirectory per skill.

    Returns:
        A SkillScanReport with usable summaries and one issue per skipped
        skill directory (parse failures and duplicate names).
    """
    summaries, issues = _collect_scan(skills_dir.resolve())
    return SkillScanReport(summaries=tuple(summaries), issues=tuple(issues))

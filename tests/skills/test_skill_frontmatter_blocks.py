"""B17 regression: YAML block scalars, continuation lines, warnings, report."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from novakit.skills import load_skill_document, scan_skills_dir
from novakit.skills.scanner import scan_skills_report


def _write(raw: Path, directory: str, content: str) -> Path:
    skill_dir = raw / directory
    skill_dir.mkdir(parents=True, exist_ok=True)
    path = skill_dir / "SKILL.md"
    path.write_text(content, encoding="utf-8")
    return path


def test_folded_block_scalar_joins_with_spaces(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    path = _write(
        root,
        "folded",
        "---\nname: folded\ndescription: >-\n  First line\n  second line\n---\n\n# Body\n",
    )

    document = load_skill_document(path, skills_dir=root)

    assert document.description == "First line second line"


def test_literal_block_scalar_preserves_newlines(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    path = _write(
        root,
        "literal",
        "---\nname: literal\ndescription: |\n  line one\n  line two\n---\n\n# Body\n",
    )

    document = load_skill_document(path, skills_dir=root)

    assert document.description == "line one\nline two\n"


def test_plain_multiline_continuation_joins_with_space(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    path = _write(
        root,
        "plain",
        "---\nname: plain\ndescription: Long intro\n  continued here\n---\n\n# Body\n",
    )

    document = load_skill_document(path, skills_dir=root)

    assert document.description == "Long intro continued here"


def test_scan_warns_on_broken_and_duplicate(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "skills"
    _write(root, "ok", "---\nname: ok\ndescription: Fine.\n---\n\n# Body\n")
    _write(root, "broken", "# no frontmatter\n")
    _write(root, "dup-a", "---\nname: same\ndescription: kept\n---\n\n# Body\n")
    _write(root, "dup-b", "---\nname: same\ndescription: dropped\n---\n\n# Body\n")

    with caplog.at_level(logging.WARNING, logger="novakit.skills.scanner"):
        summaries = scan_skills_dir(root)

    assert [summary.name for summary in summaries] == ["same", "ok"]
    assert summaries[0].description == "kept"
    warnings = [record.getMessage() for record in caplog.records]
    assert any("broken" in message for message in warnings)
    dup_warnings = [message for message in warnings if "dup-b" in message]
    assert dup_warnings and any("dup-a" in message for message in dup_warnings)


def test_scan_skills_report_structures_issues(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write(root, "ok", "---\nname: ok\ndescription: Fine.\n---\n\n# Body\n")
    _write(root, "broken", "# no frontmatter\n")

    report = scan_skills_report(root)

    assert [summary.name for summary in report.summaries] == ["ok"]
    assert len(report.issues) == 1
    issue = report.issues[0]
    assert "broken" in issue.path
    assert issue.reason

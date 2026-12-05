"""Skill models shared by scanner, catalog, and tools."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SkillSummary:
    """Provider-facing summary of one discovered skill."""

    name: str
    description: str
    path: str
    skill_md_path: str
    compatibility: str = ""
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SkillDocument:
    """Full parsed skill document and its source metadata."""

    name: str
    description: str
    path: str
    skill_md_path: str
    compatibility: str
    allowed_tools: tuple[str, ...]
    raw_content: str
    body_content: str
    frontmatter: dict[str, object]


@dataclass(frozen=True)
class SkillInstallResult:
    """Result of installing a skill package into a host-owned directory."""

    slug: str
    skill_name: str
    installed_path: str
    skill_md_path: str
    source_url: str
    replaced: bool = False


@dataclass(frozen=True)
class SkillScanIssue:
    """One non-fatal problem found while scanning a skills directory."""

    kind: str
    """Machine-readable category: "parse_error" or "duplicate"."""
    path: str
    """Skipped skill directory (or file) that caused the issue."""
    reason: str
    """Human-readable explanation of why the directory was skipped."""
    other_path: str = ""
    """For duplicates: the retained skill directory path; else empty."""


@dataclass(frozen=True)
class SkillScanReport:
    """Skill summaries plus structured diagnostics for one scan."""

    summaries: tuple[SkillSummary, ...]
    """Usable skill summaries in deterministic directory order."""
    issues: tuple[SkillScanIssue, ...]
    """Parse failures and duplicate names skipped during the scan."""

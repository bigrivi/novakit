"""Checkpoint on-disk formats: metadata, append-only entries, atomic writes."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path

from novakit.checkpoint_paths import (
    ENTRIES_FILENAME,
    META_FILENAME,
    normalize_newlines,
)

log = logging.getLogger("novakit.checkpoints")


def read_meta(directory: Path) -> dict[str, object] | None:
    """Read a checkpoint directory's metadata, or None when absent/malformed."""
    try:
        raw = (directory / META_FILENAME).read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("Ignoring malformed checkpoint meta at %s", directory)
        return None
    return payload if isinstance(payload, dict) else None


def read_entries(directory: Path) -> list[dict[str, object]]:
    """Merge an append-only log into one entry per path, first-seen order."""
    try:
        lines = (directory / ENTRIES_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    merged: dict[str, dict[str, object]] = {}
    order: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            log.warning("Ignoring malformed checkpoint entry at %s", directory)
            continue
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("path") or "")
        if not path:
            continue
        if "existed" not in entry:
            if path in merged:
                merged[path]["post_hash"] = entry.get("post_hash")
            continue
        if path not in merged:
            order.append(path)
        merged[path] = entry
    return [merged[path] for path in order]


def is_inside(path: Path, workspace: Path) -> bool:
    """Return whether *path* resolves inside *workspace*."""
    try:
        path.resolve().relative_to(workspace.resolve())
    except (OSError, ValueError):
        return False
    return True


def still_matches(path: Path, entry: dict[str, object]) -> bool:
    """Return whether the file still holds the agent's final write.

    Only newline style is forgiven: a CRLF file matches an LF post-image
    and vice versa. Any other byte difference counts as changed-since.
    """
    expected = str(entry.get("post_hash") or "")
    if not expected:
        return not entry.get("existed")
    try:
        current = hashlib.sha256(normalize_newlines(path.read_bytes())).hexdigest()
    except OSError:
        current = ""
    return current == expected


def write_atomic(path: Path, content: str) -> None:
    """Write *content* to *path* via a sibling temp file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.novakit-restore")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def prune_empty_parents(directory: Path, workspace: Path) -> None:
    """Remove empty parents from *directory* up to (not including) *workspace*."""
    current = directory
    while current != workspace and is_inside(current, workspace):
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def remove_directory(directory: Path) -> None:
    """Remove *directory* recursively, logging failures."""
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError:
        log.exception("Could not remove checkpoint directory %s", directory)

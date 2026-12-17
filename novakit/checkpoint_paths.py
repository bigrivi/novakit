"""Checkpoint path safety, constants, and identifiers."""

from __future__ import annotations

import hashlib
import ntpath
import os
from collections.abc import Callable
from pathlib import Path

MAX_SNAPSHOT_BYTES = 256 * 1024
MAX_CHECKPOINTS_PER_SESSION = 50
META_FILENAME = "meta.json"
ENTRIES_FILENAME = "entries.jsonl"

RootProvider = Callable[[], Path]


def safe_component(value: str) -> str:
    """Validate an identifier used as a single path segment under the root.

    Deny-listed inputs are empty strings, ".", "..", absolute paths, values
    with a drive, and values containing a separator or NUL byte. Anything
    else (UUIDs, dotted names, ":", "@", ...) passes through unchanged.

    Args:
        value: Candidate session or checkpoint identifier.

    Returns:
        The unchanged identifier when it is safe to join onto the store root.

    Raises:
        ValueError: When the identifier uses a denied pattern.
    """
    if not value or value in (".", ".."):
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    if "\x00" in value:
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    if "/" in value or "\\" in value:
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    if os.path.sep in value:
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    if os.path.altsep is not None and os.path.altsep in value:
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    if Path(value).is_absolute() or ntpath.isabs(value):
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    drive, _ = ntpath.splitdrive(value)
    if drive or os.path.splitdrive(value)[0]:
        raise ValueError(f"Invalid checkpoint path component: {value!r}")
    return value


def normalize_newlines(data: bytes) -> bytes:
    """Fold CRLF into LF so a Windows text-mode write hashes like the text."""
    return data.replace(b"\r\n", b"\n")


def post_hash(new_text: str) -> str:
    """Hash new text for the changed-since check, ignoring line-ending style."""
    return hashlib.sha256(normalize_newlines(new_text.encode("utf-8"))).hexdigest()


def is_within_root(root: Path, candidate: Path) -> bool:
    """Return whether *candidate* resolves strictly inside *root*."""
    try:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
    except OSError:
        return False
    return resolved != resolved_root and resolved.is_relative_to(resolved_root)


def session_directory(root: Path, session_id: str) -> Path:
    """Validate *session_id* and return its directory inside *root*.

    Raises:
        ValueError: When the identifier is unsafe or escapes the root.
    """
    safe_component(session_id)
    directory = root / session_id
    if not is_within_root(root, directory):
        raise ValueError(f"Session id escapes checkpoint root: {session_id!r}")
    return directory


def checkpoint_directory(root: Path, session_id: str, checkpoint_id: str) -> Path:
    """Validate both identifiers and return their directory inside *root*.

    Raises:
        ValueError: When an identifier is unsafe or escapes the root.
    """
    safe_component(session_id)
    safe_component(checkpoint_id)
    directory = root / session_id / checkpoint_id
    if not is_within_root(root, directory):
        raise ValueError(f"Checkpoint escapes root: {session_id!r} / {checkpoint_id!r}")
    return directory

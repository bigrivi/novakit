"""Portable file checkpoints with an explicitly supplied storage root.

The framework never chooses a home directory. Hosts provide either a fixed root
path or a callable that resolves one, then decide where checkpoint data lives.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import logging
import ntpath
import os
import shutil
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_type_hints

log = logging.getLogger(__name__)

MAX_SNAPSHOT_BYTES = 256 * 1024
MAX_CHECKPOINTS_PER_SESSION = 50
META_FILENAME = "meta.json"
ENTRIES_FILENAME = "entries.jsonl"

RootProvider = Callable[[], Path]


def _safe_component(value: str) -> str:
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


def _normalize_newlines(data: bytes) -> bytes:
    """Fold CRLF into LF so a Windows text-mode write hashes like the text."""
    return data.replace(b"\r\n", b"\n")


def _post_hash(new_text: str) -> str:
    """Hash new text for the changed-since check, ignoring line-ending style."""
    return hashlib.sha256(_normalize_newlines(new_text.encode("utf-8"))).hexdigest()


def _is_within_root(root: Path, candidate: Path) -> bool:
    """Return whether *candidate* resolves strictly inside *root*."""
    try:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
    except OSError:
        return False
    return resolved != resolved_root and resolved.is_relative_to(resolved_root)


def _session_directory(root: Path, session_id: str) -> Path:
    """Validate *session_id* and return its directory inside *root*.

    Raises:
        ValueError: When the identifier is unsafe or escapes the root.
    """
    _safe_component(session_id)
    directory = root / session_id
    if not _is_within_root(root, directory):
        raise ValueError(f"Session id escapes checkpoint root: {session_id!r}")
    return directory


def _checkpoint_directory(root: Path, session_id: str, checkpoint_id: str) -> Path:
    """Validate both identifiers and return their directory inside *root*.

    Raises:
        ValueError: When an identifier is unsafe or escapes the root.
    """
    _safe_component(session_id)
    _safe_component(checkpoint_id)
    directory = root / session_id / checkpoint_id
    if not _is_within_root(root, directory):
        raise ValueError(f"Checkpoint escapes root: {session_id!r} / {checkpoint_id!r}")
    return directory


@dataclass
class CheckpointSummary:
    """One rewind point as exposed to a host client."""

    session_id: str
    checkpoint_id: str
    label: str
    created_at: int
    files: int
    skipped: int


@dataclass
class RestoreReport:
    """Files restored, deleted, or skipped during a rewind."""

    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


@dataclass
class TurnRecorder:
    """Pre-images recorded for one turn on a specific checkpoint store."""

    store: CheckpointStore
    session_id: str
    checkpoint_id: str
    label: str
    workspace: str
    recorded: set[str] = field(default_factory=set)

    @property
    def directory(self) -> Path:
        """Directory containing this turn's checkpoint files."""
        return _checkpoint_directory(
            self.store.root, self.session_id, self.checkpoint_id
        )

    def already_recorded(self, path: Path) -> bool:
        """Return whether this turn already captured a pre-image for *path*."""
        return str(path) in self.recorded


class CheckpointStore:
    """Capture, list, restore, and prune file checkpoints under an explicit root."""

    def __init__(self, root: Path | RootProvider) -> None:
        """Create a store without performing filesystem I/O.

        Args:
            root: Fixed checkpoint directory or a callable resolving it. The
                callable form lets a host change its configured home at runtime.
        """
        if callable(root):
            self._root_provider = root
        else:
            fixed_root = root
            self._root_provider = lambda: fixed_root
        self._recorder: ContextVar[TurnRecorder | None] = ContextVar(
            f"novakit-checkpoint-{id(self)}", default=None
        )
        self._recorder_token: Token[TurnRecorder | None] | None = None

    @property
    def root(self) -> Path:
        """Resolve the host-supplied checkpoint root."""
        return Path(self._root_provider())

    def begin_turn(
        self,
        session_id: str,
        checkpoint_id: str,
        label: str,
        workspace: str | None,
    ) -> TurnRecorder | None:
        """Start capturing writes for one turn.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: User message identifier used as the rewind point.
            label: Human-readable turn label.
            workspace: Workspace boundary used during restore.

        Returns:
            The active recorder, or None when session/checkpoint identifiers are
            missing or unsafe.
        """
        if not session_id or not checkpoint_id:
            return None
        try:
            _checkpoint_directory(self.root, session_id, checkpoint_id)
        except ValueError:
            log.warning(
                "Ignoring checkpoint turn with unsafe identifiers: %r / %r",
                session_id,
                checkpoint_id,
            )
            return None
        recorder = TurnRecorder(
            store=self,
            session_id=session_id,
            checkpoint_id=checkpoint_id,
            label=label.strip()[:200],
            workspace=workspace or "",
        )
        previous_token = self._recorder_token
        self._recorder_token = None
        if previous_token is not None:
            try:
                self._recorder.reset(previous_token)
            except (RuntimeError, ValueError):
                pass
        self._recorder_token = self._recorder.set(recorder)
        return recorder

    def current_recorder(self) -> TurnRecorder | None:
        """Return the recorder for the current task, if any."""
        return self._recorder.get()

    def clear_current_recorder(self) -> None:
        """Forget the active turn recorder, if any.

        Hosts should call this when a turn ends (or before the next
        ``begin_turn``, which overwrites the recorder anyway), so a missed
        ``begin_turn`` cannot attribute the next turn's writes to the
        previous checkpoint. Uses the token saved by ``begin_turn`` when it
        still matches this context, and falls back to clearing outright.
        """
        token = self._recorder_token
        self._recorder_token = None
        if token is not None:
            try:
                self._recorder.reset(token)
                return
            except (RuntimeError, ValueError):
                pass
        self._recorder.set(None)

    def wrap_write_tool(self, func: Callable[..., object]) -> Callable[..., object]:
        """Wrap a file-writing tool so each call auto-records a pre-image.

        The wrapper snapshots the target file before calling *func* and calls
        :meth:`record_write` after it, so hosts no longer hand-thread
        ``record_write`` through every write tool. With no active recorder
        ``record_write`` is already a no-op, so the wrapper is safe outside
        a turn too.

        Path convention (documented limit: the first string wins, even when
        a tool takes several paths — tools with multiple file arguments
        should record each path explicitly instead of using this wrapper):

        1. the first non-empty ``path`` / ``filePath`` / ``file_path``
           keyword argument that is a string (or path-like);
        2. otherwise the first positional argument that is a string (or
           path-like), typically the file path;
        3. when neither exists, *func* runs unrecorded (debug-logged).

        Before/after images are read as UTF-8 with undecodable bytes
        replaced (so binary pre-images still hit the existing
        ``skipped="binary"`` guard); an unreadable file snapshots as
        ``None`` with a warning, and a file missing after the call records
        an empty new text. When *func* raises, the on-disk change is still
        recorded before the exception propagates. The return value passes
        through untouched.

        Args:
            func: Sync function, async function, or function returning an
                awaitable (same dispatch as the agent tool runner).

        Returns:
            An async wrapper with the original name, docstring, and
            resolved annotations/signature, so ``@tool`` schema inference
            sees the same parameters as *func*.

        Note:
            Recording still needs a turn recorder: wire
            ``AgentPorts(begin_turn=store.begin_turn)`` (or call
            ``begin_turn`` directly) and prefer ``clear_current_recorder()``
            when the turn ends.
        """
        try:
            original_signature = inspect.signature(func)
        except (TypeError, ValueError):
            original_signature = None
        try:
            resolved_hints = get_type_hints(func, include_extras=True)
        except Exception:
            resolved_hints = {}

        @functools.wraps(func)
        async def wrapper(*args: object, **kwargs: object) -> object:
            target = _tool_path(args, kwargs)
            if target is None:
                log.debug(
                    "wrap_write_tool: no path argument for %s; running unrecorded",
                    getattr(func, "__name__", func),
                )
                return await _call_tool(func, args, kwargs)
            before = _snapshot_text(target)
            try:
                result = await _call_tool(func, args, kwargs)
            except Exception:
                self.record_write(target, before, _snapshot_text(target) or "")
                raise
            self.record_write(target, before, _snapshot_text(target) or "")
            return result

        if resolved_hints:
            wrapper.__annotations__ = {
                **getattr(wrapper, "__annotations__", {}),
                **resolved_hints,
            }
        if original_signature is not None:
            wrapper.__signature__ = original_signature  # type: ignore[attr-defined]
        return wrapper

    def record_write(self, path: Path, old_text: str | None, new_text: str) -> None:
        """Capture a file pre-image before the host applies *new_text*.

        Args:
            path: File the host is about to write.
            old_text: Previous text, or None when the file did not exist.
            new_text: New text used to compute the post-image hash.
        """
        recorder = self.current_recorder()
        if recorder is None:
            return
        if recorder.already_recorded(path):
            self._append_entry(
                recorder,
                {
                    "path": str(path),
                    "post_hash": _post_hash(new_text),
                },
            )
            return
        recorder.recorded.add(str(path))

        entry: dict[str, object] = {
            "path": str(path),
            "existed": old_text is not None,
            "post_hash": _post_hash(new_text),
        }
        if old_text is None:
            entry["content"] = None
        elif "\x00" in old_text:
            entry["skipped"] = "binary"
        elif len(old_text.encode("utf-8")) > MAX_SNAPSHOT_BYTES:
            entry["skipped"] = "too-large"
        else:
            entry["content"] = old_text

        try:
            self._append_entry(recorder, entry)
        except OSError:
            log.exception("Checkpoint write failed for %s", path)

    def list_checkpoints(self, session_id: str) -> list[CheckpointSummary]:
        """List a session's checkpoints, newest first.

        Args:
            session_id: Session whose checkpoints should be listed.

        Returns:
            Summary records ordered by creation time.
        """
        try:
            directory = _session_directory(self.root, session_id)
        except ValueError:
            return []
        try:
            children = [item for item in directory.iterdir() if item.is_dir()]
        except OSError:
            return []

        summaries: list[tuple[int, CheckpointSummary]] = []
        for child in children:
            meta = _read_meta(child)
            if meta is None:
                continue
            entries = _read_entries(child)
            try:
                tie_break = child.stat().st_mtime_ns
            except OSError:
                tie_break = 0
            summaries.append(
                (
                    tie_break,
                    CheckpointSummary(
                        session_id=session_id,
                        checkpoint_id=str(meta.get("checkpoint_id") or child.name),
                        label=str(meta.get("label") or ""),
                        created_at=int(str(meta.get("created_at") or 0)),
                        files=len(entries),
                        skipped=sum(1 for entry in entries if entry.get("skipped")),
                    ),
                )
            )
        summaries.sort(key=lambda pair: (pair[1].created_at, pair[0]), reverse=True)
        return [summary for _, summary in summaries]

    def restore_files(
        self,
        session_id: str,
        checkpoint_id: str,
        *,
        force: bool = False,
    ) -> RestoreReport:
        """Restore captured files while respecting workspace and conflict checks.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: Rewind point to restore.
            force: Restore even when a file changed after the agent wrote it.

        Returns:
            A report of restored, deleted, and skipped paths.

        Raises:
            FileNotFoundError: When the checkpoint does not exist.
            ValueError: When a session or checkpoint identifier is unsafe.
        """
        directory = _checkpoint_directory(self.root, session_id, checkpoint_id)
        meta = _read_meta(directory)
        if meta is None:
            raise FileNotFoundError(f"No checkpoint {checkpoint_id} for {session_id}")

        workspace = Path(str(meta.get("workspace") or ""))
        report = RestoreReport()
        for entry in _read_entries(directory):
            path_text = str(entry.get("path") or "")
            path = Path(path_text)
            if not path_text:
                report.skipped.append({"path": path_text, "reason": "no-path"})
                continue
            if not workspace.is_dir() or not _is_inside(path, workspace):
                report.skipped.append(
                    {"path": path_text, "reason": "outside-workspace"}
                )
                continue

            reason = str(entry.get("skipped") or "")
            if reason:
                report.skipped.append({"path": path_text, "reason": reason})
                continue
            if not force and not _still_matches(path, entry):
                report.skipped.append({"path": path_text, "reason": "changed-since"})
                continue

            try:
                if entry.get("existed"):
                    _write_atomic(path, str(entry.get("content") or ""))
                    report.restored.append(path_text)
                elif path.exists():
                    path.unlink()
                    _prune_empty_parents(path.parent, workspace)
                    report.deleted.append(path_text)
                else:
                    report.deleted.append(path_text)
            except OSError as error:
                log.exception("Restore failed for %s", path)
                report.skipped.append({"path": path_text, "reason": f"error: {error}"})
        return report

    def discard_checkpoints_from(self, session_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint and every newer checkpoint for the session.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: Oldest rewind point to discard.

        Raises:
            ValueError: When a session or checkpoint identifier is unsafe.
        """
        _safe_component(session_id)
        _safe_component(checkpoint_id)
        summaries = self.list_checkpoints(session_id)
        index = next(
            (
                position
                for position, item in enumerate(summaries)
                if item.checkpoint_id == checkpoint_id
            ),
            None,
        )
        if index is None:
            return
        for stale in summaries[: index + 1]:
            try:
                stale_dir = _checkpoint_directory(
                    self.root, session_id, stale.checkpoint_id
                )
            except ValueError:
                log.warning(
                    "Skipping discard of checkpoint with unsafe id: %r",
                    stale.checkpoint_id,
                )
                continue
            _remove(stale_dir)

    def prune_session(self, session_id: str) -> None:
        """Keep only the newest configured number of checkpoints for a session.

        Args:
            session_id: Session whose old checkpoints should be pruned.
        """
        try:
            directory = _session_directory(self.root, session_id)
        except ValueError:
            log.warning("Ignoring prune with unsafe session id: %r", session_id)
            return
        try:
            children = sorted(
                (item for item in directory.iterdir() if item.is_dir()),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return
        for stale in children[MAX_CHECKPOINTS_PER_SESSION:]:
            _remove(stale)

    def remove_session(self, session_id: str) -> None:
        """Delete all checkpoints owned by a session.

        Args:
            session_id: Session whose checkpoint directory should be removed.

        Raises:
            ValueError: When the session identifier is unsafe.
        """
        _remove(_session_directory(self.root, session_id))

    def session_paths(self, session_id: str) -> set[str]:
        """Return every file path recorded by any checkpoint for a session.

        Args:
            session_id: Session whose touched paths should be returned.

        Returns:
            Absolute path strings captured by the session.
        """
        try:
            directory = _session_directory(self.root, session_id)
        except ValueError:
            return set()
        try:
            children = [item for item in directory.iterdir() if item.is_dir()]
        except OSError:
            return set()
        paths: set[str] = set()
        for child in children:
            for entry in _read_entries(child):
                path = str(entry.get("path") or "")
                if path:
                    paths.add(path)
        return paths

    def _append_entry(self, recorder: TurnRecorder, entry: dict[str, object]) -> None:
        directory = recorder.directory
        directory.mkdir(parents=True, exist_ok=True)
        meta = directory / META_FILENAME
        if not meta.exists():
            meta.write_text(
                json.dumps(
                    {
                        "session_id": recorder.session_id,
                        "checkpoint_id": recorder.checkpoint_id,
                        "label": recorder.label,
                        "workspace": recorder.workspace,
                        "created_at": int(time.time() * 1000),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.prune_session(recorder.session_id)
        with (directory / ENTRIES_FILENAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_meta(directory: Path) -> dict[str, object] | None:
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


def _read_entries(directory: Path) -> list[dict[str, object]]:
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


def _is_inside(path: Path, workspace: Path) -> bool:
    try:
        path.resolve().relative_to(workspace.resolve())
    except (OSError, ValueError):
        return False
    return True


def _still_matches(path: Path, entry: dict[str, object]) -> bool:
    """Return whether the file still holds the agent's final write.

    Only newline style is forgiven: a CRLF file matches an LF post-image
    and vice versa. Any other byte difference counts as changed-since.
    """
    expected = str(entry.get("post_hash") or "")
    if not expected:
        return not entry.get("existed")
    try:
        current = hashlib.sha256(_normalize_newlines(path.read_bytes())).hexdigest()
    except OSError:
        current = ""
    return current == expected


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.novakit-restore")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _prune_empty_parents(directory: Path, workspace: Path) -> None:
    current = directory
    while current != workspace and _is_inside(current, workspace):
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def _remove(directory: Path) -> None:
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError:
        log.exception("Could not remove checkpoint directory %s", directory)


#: Keyword arguments checked first when locating a wrapped tool's target file.
_PATH_KWARGS = ("path", "filePath", "file_path")


def _tool_path(args: tuple[object, ...], kwargs: dict[str, object]) -> Path | None:
    """Find the file a wrapped write tool targets (path convention).

    Prefers the ``path`` / ``filePath`` / ``file_path`` keyword arguments,
    then falls back to the first positional string-or-path-like argument.
    """
    for key in _PATH_KWARGS:
        value = kwargs.get(key)
        if isinstance(value, (str, os.PathLike)) and str(value):
            return Path(value)
    for value in args:
        if isinstance(value, (str, os.PathLike)) and str(value):
            return Path(value)
    return None


def _snapshot_text(path: Path) -> str | None:
    """Read *path* as text, or None when it is missing or unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError:
        log.warning("Checkpoint snapshot read failed for %s", path)
        return None


async def _call_tool(
    func: Callable[..., object], args: tuple[object, ...], kwargs: dict[str, object]
) -> object:
    """Run *func* the way the agent tool runner does (B3 dispatch)."""
    if inspect.iscoroutinefunction(func):
        return await func(*args, **kwargs)
    result = await asyncio.to_thread(func, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


__all__ = [
    "ENTRIES_FILENAME",
    "MAX_CHECKPOINTS_PER_SESSION",
    "MAX_SNAPSHOT_BYTES",
    "META_FILENAME",
    "CheckpointStore",
    "CheckpointSummary",
    "RestoreReport",
    "RootProvider",
    "TurnRecorder",
]

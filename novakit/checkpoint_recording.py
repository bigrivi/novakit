"""Turn recording: capture write pre-images while a turn is active."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import os
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, get_type_hints

from novakit.checkpoint_paths import (
    ENTRIES_FILENAME,
    MAX_SNAPSHOT_BYTES,
    META_FILENAME,
    RootProvider,
    checkpoint_directory,
    post_hash,
)

log = logging.getLogger("novakit.checkpoints")


class RootedStore(Protocol):
    """What a :class:`TurnRecorder` needs from its store."""

    @property
    def root(self) -> Path:
        """Resolve the host-supplied checkpoint root."""
        ...


@dataclass
class TurnRecorder:
    """Pre-images recorded for one turn on a specific checkpoint store."""

    store: RootedStore
    session_id: str
    checkpoint_id: str
    label: str
    workspace: str
    recorded: set[str] = field(default_factory=set)

    @property
    def directory(self) -> Path:
        """Directory containing this turn's checkpoint files."""
        return checkpoint_directory(
            self.store.root, self.session_id, self.checkpoint_id
        )

    def already_recorded(self, path: Path) -> bool:
        """Return whether this turn already captured a pre-image for *path*."""
        return str(path) in self.recorded


class TurnRecorderSession:
    """Own the active turn recorder for one checkpoint store."""

    def __init__(
        self,
        root: RootProvider,
        prune_session: Callable[[str], None],
    ) -> None:
        """Bind the root provider and the after-first-entry prune callback.

        Args:
            root: Callable resolving the checkpoint storage root.
            prune_session: Called once when a recorder first writes its meta,
                so the per-session checkpoint cap is enforced.
        """
        self._root = root
        self._prune_session = prune_session
        self._recorder: ContextVar[TurnRecorder | None] = ContextVar(
            f"novakit-checkpoint-recorder-{id(self)}", default=None
        )
        self._recorder_token: Token[TurnRecorder | None] | None = None

    def begin_turn(
        self,
        session_id: str,
        checkpoint_id: str,
        label: str,
        workspace: str | None,
        store: RootedStore,
    ) -> TurnRecorder | None:
        """Start capturing writes for one turn.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: User message identifier used as the rewind point.
            label: Human-readable turn label.
            workspace: Workspace boundary used during restore.
            store: Store the recorder belongs to.

        Returns:
            The active recorder, or None when session/checkpoint identifiers are
            missing or unsafe.
        """
        if not session_id or not checkpoint_id:
            return None
        try:
            checkpoint_directory(self._root(), session_id, checkpoint_id)
        except ValueError:
            log.warning(
                "Ignoring checkpoint turn with unsafe identifiers: %r / %r",
                session_id,
                checkpoint_id,
            )
            return None
        recorder = TurnRecorder(
            store=store,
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

    def current(self) -> TurnRecorder | None:
        """Return the recorder for the current task, if any."""
        return self._recorder.get()

    def clear(self) -> None:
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

    def record_write(self, path: Path, old_text: str | None, new_text: str) -> None:
        """Capture a file pre-image before the host applies *new_text*.

        Args:
            path: File the host is about to write.
            old_text: Previous text, or None when the file did not exist.
            new_text: New text used to compute the post-image hash.
        """
        recorder = self.current()
        if recorder is None:
            return
        if recorder.already_recorded(path):
            self._append_entry(
                recorder,
                {
                    "path": str(path),
                    "post_hash": post_hash(new_text),
                },
            )
            return
        recorder.recorded.add(str(path))

        entry: dict[str, object] = {
            "path": str(path),
            "existed": old_text is not None,
            "post_hash": post_hash(new_text),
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
            target = tool_path(args, kwargs)
            if target is None:
                log.debug(
                    "wrap_write_tool: no path argument for %s; running unrecorded",
                    getattr(func, "__name__", func),
                )
                return await call_tool(func, args, kwargs)
            before = snapshot_text(target)
            try:
                result = await call_tool(func, args, kwargs)
            except Exception:
                self.record_write(target, before, snapshot_text(target) or "")
                raise
            self.record_write(target, before, snapshot_text(target) or "")
            return result

        if resolved_hints:
            wrapper.__annotations__ = {
                **getattr(wrapper, "__annotations__", {}),
                **resolved_hints,
            }
        if original_signature is not None:
            wrapper.__signature__ = original_signature  # type: ignore[attr-defined]
        return wrapper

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
            self._prune_session(recorder.session_id)
        with (directory / ENTRIES_FILENAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


#: Keyword arguments checked first when locating a wrapped tool's target file.
PATH_KWARGS = ("path", "filePath", "file_path")


def tool_path(args: tuple[object, ...], kwargs: dict[str, object]) -> Path | None:
    """Find the file a wrapped write tool targets (path convention).

    Prefers the ``path`` / ``filePath`` / ``file_path`` keyword arguments,
    then falls back to the first positional string-or-path-like argument.
    """
    for key in PATH_KWARGS:
        value = kwargs.get(key)
        if isinstance(value, (str, os.PathLike)) and str(value):
            return Path(value)
    for value in args:
        if isinstance(value, (str, os.PathLike)) and str(value):
            return Path(value)
    return None


def snapshot_text(path: Path) -> str | None:
    """Read *path* as text, or None when it is missing or unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError:
        log.warning("Checkpoint snapshot read failed for %s", path)
        return None


async def call_tool(
    func: Callable[..., object], args: tuple[object, ...], kwargs: dict[str, object]
) -> object:
    """Run *func* the way the agent tool runner does (B3 dispatch)."""
    if inspect.iscoroutinefunction(func):
        return await func(*args, **kwargs)
    result = await asyncio.to_thread(func, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result

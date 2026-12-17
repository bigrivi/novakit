"""Portable file checkpoints with an explicitly supplied storage root.

The framework never chooses a home directory. Hosts provide either a fixed root
path or a callable that resolves one, then decide where checkpoint data lives.
Recording lives in ``novakit.checkpoint_recording``, listing and pruning in
``novakit.checkpoint_catalog``, and restore in ``novakit.checkpoint_restore``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from novakit.checkpoint_catalog import CheckpointCatalog, CheckpointSummary
from novakit.checkpoint_paths import (
    ENTRIES_FILENAME,
    MAX_CHECKPOINTS_PER_SESSION,
    MAX_SNAPSHOT_BYTES,
    META_FILENAME,
    RootProvider,
)
from novakit.checkpoint_paths import (
    checkpoint_directory as _cp_directory,
)
from novakit.checkpoint_paths import is_within_root as _cp_is_within_root
from novakit.checkpoint_paths import safe_component as _cp_safe_component
from novakit.checkpoint_paths import session_directory as _cp_session_directory
from novakit.checkpoint_recording import TurnRecorder, TurnRecorderSession
from novakit.checkpoint_restore import CheckpointRestorer, RestoreReport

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
    "_checkpoint_directory",
    "_is_within_root",
    "_safe_component",
    "_session_directory",
]

# Backwards-compatible private aliases: tests and hosts may still import these
# helpers from ``novakit.checkpoints``.
_checkpoint_directory = _cp_directory
_is_within_root = _cp_is_within_root
_safe_component = _cp_safe_component
_session_directory = _cp_session_directory


class CheckpointStore:
    """Capture, list, restore, and prune file checkpoints under an explicit root."""

    def __init__(self, root: Path | RootProvider) -> None:
        """Create a store without performing filesystem I/O.

        Args:
            root: Fixed checkpoint directory or a callable resolving it. The
                callable form lets a host change its configured home at runtime.
        """
        if callable(root):
            self._root_provider: RootProvider = root
        else:
            fixed_root = root
            self._root_provider = lambda: fixed_root
        self._catalog = CheckpointCatalog(self._root_provider)
        self._restorer = CheckpointRestorer(self._root_provider)
        self._recording = TurnRecorderSession(
            self._root_provider, prune_session=self._catalog.prune_session
        )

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
        return self._recording.begin_turn(
            session_id, checkpoint_id, label, workspace, store=self
        )

    def current_recorder(self) -> TurnRecorder | None:
        """Return the recorder for the current task, if any."""
        return self._recording.current()

    def clear_current_recorder(self) -> None:
        """Forget the active turn recorder, if any."""
        self._recording.clear()

    def wrap_write_tool(self, func: Callable[..., object]) -> Callable[..., object]:
        """Wrap a file-writing tool so each call auto-records a pre-image."""
        return self._recording.wrap_write_tool(func)

    def record_write(self, path: Path, old_text: str | None, new_text: str) -> None:
        """Capture a file pre-image before the host applies *new_text*.

        Args:
            path: File the host is about to write.
            old_text: Previous text, or None when the file did not exist.
            new_text: New text used to compute the post-image hash.
        """
        self._recording.record_write(path, old_text, new_text)

    def list_checkpoints(self, session_id: str) -> list[CheckpointSummary]:
        """List a session's checkpoints, newest first.

        Args:
            session_id: Session whose checkpoints should be listed.

        Returns:
            Summary records ordered by creation time.
        """
        return self._catalog.list_checkpoints(session_id)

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
        return self._restorer.restore(session_id, checkpoint_id, force=force)

    def discard_checkpoints_from(self, session_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint and every newer checkpoint for the session.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: Oldest rewind point to discard.

        Raises:
            ValueError: When a session or checkpoint identifier is unsafe.
        """
        self._catalog.discard_from(session_id, checkpoint_id)

    def prune_session(self, session_id: str) -> None:
        """Keep only the newest configured number of checkpoints for a session.

        Args:
            session_id: Session whose old checkpoints should be pruned.
        """
        self._catalog.prune_session(session_id)

    def remove_session(self, session_id: str) -> None:
        """Delete all checkpoints owned by a session.

        Args:
            session_id: Session whose checkpoint directory should be removed.

        Raises:
            ValueError: When the session identifier is unsafe.
        """
        self._catalog.remove_session(session_id)

    def session_paths(self, session_id: str) -> set[str]:
        """Return every file path recorded by any checkpoint for a session.

        Args:
            session_id: Session whose touched paths should be returned.

        Returns:
            Absolute path strings captured by the session.
        """
        return self._catalog.session_paths(session_id)

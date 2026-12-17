"""Checkpoint listing, pruning, discarding, and session-path queries."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from novakit.checkpoint_io import read_entries, read_meta, remove_directory
from novakit.checkpoint_paths import (
    MAX_CHECKPOINTS_PER_SESSION,
    RootProvider,
    checkpoint_directory,
    safe_component,
    session_directory,
)

log = logging.getLogger("novakit.checkpoints")


@dataclass
class CheckpointSummary:
    """One rewind point as exposed to a host client."""

    session_id: str
    checkpoint_id: str
    label: str
    created_at: int
    files: int
    skipped: int


class CheckpointCatalog:
    """List and garbage-collect checkpoints under one storage root."""

    def __init__(self, root: RootProvider) -> None:
        """Bind the checkpoint root provider.

        Args:
            root: Callable resolving the checkpoint storage root.
        """
        self._root = root

    def list_checkpoints(self, session_id: str) -> list[CheckpointSummary]:
        """List a session's checkpoints, newest first.

        Args:
            session_id: Session whose checkpoints should be listed.

        Returns:
            Summary records ordered by creation time.
        """
        try:
            directory = session_directory(self._root(), session_id)
        except ValueError:
            return []
        try:
            children = [item for item in directory.iterdir() if item.is_dir()]
        except OSError:
            return []

        summaries: list[tuple[int, CheckpointSummary]] = []
        for child in children:
            meta = read_meta(child)
            if meta is None:
                continue
            entries = read_entries(child)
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

    def discard_from(self, session_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint and every newer checkpoint for the session.

        Args:
            session_id: Owning session identifier.
            checkpoint_id: Oldest rewind point to discard.

        Raises:
            ValueError: When a session or checkpoint identifier is unsafe.
        """
        safe_component(session_id)
        safe_component(checkpoint_id)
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
                stale_dir = checkpoint_directory(
                    self._root(), session_id, stale.checkpoint_id
                )
            except ValueError:
                log.warning(
                    "Skipping discard of checkpoint with unsafe id: %r",
                    stale.checkpoint_id,
                )
                continue
            remove_directory(stale_dir)

    def prune_session(self, session_id: str) -> None:
        """Keep only the newest configured number of checkpoints for a session.

        Args:
            session_id: Session whose old checkpoints should be pruned.
        """
        try:
            directory = session_directory(self._root(), session_id)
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
            remove_directory(stale)

    def remove_session(self, session_id: str) -> None:
        """Delete all checkpoints owned by a session.

        Args:
            session_id: Session whose checkpoint directory should be removed.

        Raises:
            ValueError: When the session identifier is unsafe.
        """
        remove_directory(session_directory(self._root(), session_id))

    def session_paths(self, session_id: str) -> set[str]:
        """Return every file path recorded by any checkpoint for a session.

        Args:
            session_id: Session whose touched paths should be returned.

        Returns:
            Absolute path strings captured by the session.
        """
        try:
            directory = session_directory(self._root(), session_id)
        except ValueError:
            return set()
        try:
            children = [item for item in directory.iterdir() if item.is_dir()]
        except OSError:
            return set()
        paths: set[str] = set()
        for child in children:
            for entry in read_entries(child):
                path = str(entry.get("path") or "")
                if path:
                    paths.add(path)
        return paths

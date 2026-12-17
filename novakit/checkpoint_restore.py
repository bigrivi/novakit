"""Restore captured files for one checkpoint."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from novakit.checkpoint_io import (
    is_inside,
    prune_empty_parents,
    read_entries,
    read_meta,
    still_matches,
    write_atomic,
)
from novakit.checkpoint_paths import RootProvider, checkpoint_directory

log = logging.getLogger("novakit.checkpoints")


@dataclass
class RestoreReport:
    """Files restored, deleted, or skipped during a rewind."""

    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


class CheckpointRestorer:
    """Restore one checkpoint's files while respecting its workspace bounds."""

    def __init__(self, root: RootProvider) -> None:
        """Bind the checkpoint root provider.

        Args:
            root: Callable resolving the checkpoint storage root.
        """
        self._root = root

    def restore(
        self, session_id: str, checkpoint_id: str, *, force: bool = False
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
        directory = checkpoint_directory(self._root(), session_id, checkpoint_id)
        meta = read_meta(directory)
        if meta is None:
            raise FileNotFoundError(f"No checkpoint {checkpoint_id} for {session_id}")

        workspace = Path(str(meta.get("workspace") or ""))
        report = RestoreReport()
        for entry in read_entries(directory):
            path_text = str(entry.get("path") or "")
            path = Path(path_text)
            if not path_text:
                report.skipped.append({"path": path_text, "reason": "no-path"})
                continue
            if not workspace.is_dir() or not is_inside(path, workspace):
                report.skipped.append(
                    {"path": path_text, "reason": "outside-workspace"}
                )
                continue

            reason = str(entry.get("skipped") or "")
            if reason:
                report.skipped.append({"path": path_text, "reason": reason})
                continue
            if not force and not still_matches(path, entry):
                report.skipped.append({"path": path_text, "reason": "changed-since"})
                continue

            try:
                if entry.get("existed"):
                    write_atomic(path, str(entry.get("content") or ""))
                    report.restored.append(path_text)
                elif path.exists():
                    path.unlink()
                    prune_empty_parents(path.parent, workspace)
                    report.deleted.append(path_text)
                else:
                    report.deleted.append(path_text)
            except OSError as error:
                log.exception("Restore failed for %s", path)
                report.skipped.append({"path": path_text, "reason": f"error: {error}"})
        return report

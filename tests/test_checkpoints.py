"""Direct tests for portable checkpoints with an explicit storage root."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from novakit.checkpoints import (
    ENTRIES_FILENAME,
    MAX_CHECKPOINTS_PER_SESSION,
    MAX_SNAPSHOT_BYTES,
    META_FILENAME,
    CheckpointStore,
    TurnRecorder,
    _checkpoint_directory,
    _is_within_root,
    _safe_component,
    _session_directory,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def store(tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(tmp_path / "checkpoints")


def _begin(
    store: CheckpointStore,
    workspace: Path,
    checkpoint_id: str = "msg-1",
) -> None:
    store.begin_turn(
        session_id="s1",
        checkpoint_id=checkpoint_id,
        label="do the thing",
        workspace=str(workspace),
    )


def test_captures_pre_image_and_post_hash(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    _begin(store, workspace)

    store.record_write(target, "old\n", "new\n")
    target.write_text("new\n", encoding="utf-8")

    summaries = store.list_checkpoints("s1")
    assert [item.checkpoint_id for item in summaries] == ["msg-1"]
    assert summaries[0].files == 1
    assert summaries[0].label == "do the thing"


def test_restores_first_pre_image_for_repeated_writes(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "a.txt"
    target.write_text("first\n", encoding="utf-8")
    _begin(store, workspace)

    store.record_write(target, "first\n", "second\n")
    store.record_write(target, "second\n", "third\n")
    target.write_text("third\n", encoding="utf-8")

    report = store.restore_files("s1", "msg-1")

    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "first\n"


def test_restore_deletes_files_created_by_the_turn(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "nested" / "new.txt"
    target.parent.mkdir()
    _begin(store, workspace)

    store.record_write(target, None, "hello\n")
    target.write_text("hello\n", encoding="utf-8")

    report = store.restore_files("s1", "msg-1")

    assert report.deleted == [str(target)]
    assert not target.exists()
    assert not target.parent.exists()


def test_binary_and_oversized_pre_images_are_reported(
    store: CheckpointStore, workspace: Path
) -> None:
    binary = workspace / "bin.dat"
    big = workspace / "big.txt"
    binary.write_bytes(b"\x00\x01")
    _begin(store, workspace)

    store.record_write(binary, "\x00binary", "x")
    store.record_write(big, "x" * (MAX_SNAPSHOT_BYTES + 1), "y")

    report = store.restore_files("s1", "msg-1")
    reasons = {item["path"]: item["reason"] for item in report.skipped}
    assert reasons[str(binary)] == "binary"
    assert reasons[str(big)] == "too-large"


def test_changed_since_requires_force(store: CheckpointStore, workspace: Path) -> None:
    target = workspace / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    _begin(store, workspace)
    store.record_write(target, "old\n", "agent\n")
    target.write_text("agent\n", encoding="utf-8")
    target.write_text("human\n", encoding="utf-8")

    report = store.restore_files("s1", "msg-1")

    assert report.restored == []
    assert report.skipped == [{"path": str(target), "reason": "changed-since"}]
    assert target.read_text(encoding="utf-8") == "human\n"

    forced = store.restore_files("s1", "msg-1", force=True)
    assert forced.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "old\n"


def test_restore_refuses_paths_outside_workspace(
    store: CheckpointStore, workspace: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep\n", encoding="utf-8")
    directory = store.root / "s1" / "msg-1"
    directory.mkdir(parents=True)
    (directory / META_FILENAME).write_text(
        json.dumps({"checkpoint_id": "msg-1", "workspace": str(workspace)}),
        encoding="utf-8",
    )
    (directory / ENTRIES_FILENAME).write_text(
        json.dumps({"path": str(outside), "existed": False, "post_hash": "x"}) + "\n",
        encoding="utf-8",
    )

    report = store.restore_files("s1", "msg-1")

    assert report.skipped == [{"path": str(outside), "reason": "outside-workspace"}]
    assert outside.read_text(encoding="utf-8") == "keep\n"


def test_missing_checkpoint_raises(store: CheckpointStore) -> None:
    with pytest.raises(FileNotFoundError):
        store.restore_files("s1", "missing")


def test_discard_removes_target_and_newer_checkpoints(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "a.txt"
    target.write_text("a\n", encoding="utf-8")
    for checkpoint_id in ("msg-1", "msg-2", "msg-3"):
        _begin(store, workspace, checkpoint_id)
        store.record_write(target, "a\n", checkpoint_id)

    store.discard_checkpoints_from("s1", "msg-2")

    assert [item.checkpoint_id for item in store.list_checkpoints("s1")] == ["msg-1"]


def test_session_paths_returns_unique_captured_paths(
    store: CheckpointStore, workspace: Path
) -> None:
    first = workspace / "a.txt"
    second = workspace / "b.txt"
    _begin(store, workspace)
    store.record_write(first, None, "a")
    store.record_write(second, None, "b")
    store.record_write(first, "a", "aa")

    assert store.session_paths("s1") == {str(first), str(second)}


def test_explicit_root_does_not_create_user_directories(
    store: CheckpointStore,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    nova_home = tmp_path / "nova-home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NOVA_HOME", str(nova_home))
    target = workspace / "a.txt"
    _begin(store, workspace)
    store.record_write(target, None, "new")

    assert not home.exists()
    assert not nova_home.exists()


def test_callable_root_and_missing_turn_identifiers(tmp_path: Path) -> None:
    root = tmp_path / "first"
    store = CheckpointStore(lambda: root)

    assert store.begin_turn("", "msg", "label", None) is None
    assert store.begin_turn("s1", "", "label", None) is None
    store.record_write(tmp_path / "ignored.txt", None, "new")
    assert store.list_checkpoints("missing") == []

    root = tmp_path / "second"
    assert store.root == root


def test_malformed_metadata_is_ignored(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    directory = store.root / "s1" / "msg-1"
    directory.mkdir(parents=True)
    (directory / META_FILENAME).write_text("not json", encoding="utf-8")

    assert store.list_checkpoints("s1") == []


def test_restore_handles_already_missing_created_file(
    store: CheckpointStore, workspace: Path
) -> None:
    missing = workspace / "missing.txt"
    directory = store.root / "s1" / "msg-1"
    directory.mkdir(parents=True)
    (directory / META_FILENAME).write_text(
        json.dumps({"checkpoint_id": "msg-1", "workspace": str(workspace)}),
        encoding="utf-8",
    )
    (directory / ENTRIES_FILENAME).write_text(
        "\n".join(
            [
                json.dumps({"path": str(missing), "existed": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = store.restore_files("s1", "msg-1")

    assert report.skipped == []
    assert report.deleted == [str(missing)]


def test_malformed_and_partial_entries_are_ignored(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "a.txt"
    directory = store.root / "s1" / "msg-1"
    directory.mkdir(parents=True)
    (directory / META_FILENAME).write_text(
        json.dumps({"checkpoint_id": "msg-1", "workspace": str(workspace)}),
        encoding="utf-8",
    )
    (directory / ENTRIES_FILENAME).write_text(
        "\n".join(
            [
                "not json",
                "[]",
                json.dumps({"path": ""}),
                json.dumps({"path": str(target), "post_hash": "update-only"}),
                json.dumps({"path": str(target), "existed": True, "content": "old"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert store.session_paths("s1") == {str(target)}
    assert store.list_checkpoints("s1")[0].files == 1


def test_discard_unknown_and_remove_missing_are_noops(store: CheckpointStore) -> None:
    store.discard_checkpoints_from("s1", "missing")
    store.remove_session("s1")


def test_b13_remove_session_empty_id_preserves_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    keeper = root / "keep.txt"
    keeper.write_text("keep\n", encoding="utf-8")
    store = CheckpointStore(root)

    rejected = False
    try:
        store.remove_session("")
    except ValueError:
        rejected = True

    assert root.exists()
    assert keeper.read_text(encoding="utf-8") == "keep\n"
    assert rejected


def test_b13_remove_session_dotdot_does_not_escape_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    keeper = other / "keep.txt"
    keeper.write_text("keep\n", encoding="utf-8")
    store = CheckpointStore(root)

    rejected = False
    try:
        store.remove_session("../other")
    except ValueError:
        rejected = True

    assert other.exists()
    assert keeper.read_text(encoding="utf-8") == "keep\n"
    assert rejected


def test_b13_remove_session_absolute_path_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    victim = tmp_path / "victim"
    root.mkdir()
    victim.mkdir()
    keeper = victim / "keep.txt"
    keeper.write_text("keep\n", encoding="utf-8")
    store = CheckpointStore(root)

    rejected = False
    try:
        store.remove_session(str(victim))
    except ValueError:
        rejected = True

    assert victim.exists()
    assert keeper.read_text(encoding="utf-8") == "keep\n"
    assert rejected


def test_b13_begin_turn_traversal_does_not_escape_root(
    tmp_path: Path, workspace: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    store = CheckpointStore(root)
    target = workspace / "a.txt"

    recorder = store.begin_turn("../escaped", "msg-1", "label", str(workspace))
    store.record_write(target, None, "new\n")

    assert not (tmp_path / "escaped").exists()
    assert recorder is None


def _plant_checkpoint(
    root: Path,
    session_id: str,
    checkpoint_id: str,
    workspace: Path,
    entries: list[dict[str, object]] | None = None,
    created_at: int = 1,
    stored_id: str | None = None,
) -> Path:
    """Create a checkpoint directory with controlled meta/entries content."""
    directory = root / session_id / checkpoint_id
    directory.mkdir(parents=True)
    (directory / META_FILENAME).write_text(
        json.dumps(
            {
                "checkpoint_id": stored_id or checkpoint_id,
                "workspace": str(workspace),
                "created_at": created_at,
            }
        ),
        encoding="utf-8",
    )
    if entries is not None:
        (directory / ENTRIES_FILENAME).write_text(
            "\n".join(json.dumps(entry) for entry in entries) + "\n",
            encoding="utf-8",
        )
    return directory


def _try_symlink(link: Path, target: Path) -> bool:
    """Create a directory symlink, returning False when unsupported."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    return True


def test_b13_safe_component_rejects_dangerous_patterns() -> None:
    for bad in ["", ".", "..", "a/b", "../x", "a\\b", "a\x00b", "/abs", "C:x"]:
        with pytest.raises(ValueError):
            _safe_component(bad)


def test_b13_safe_component_allows_host_ids() -> None:
    assert (
        _safe_component("550e8400-e29b-41d4-a716-446655440000")
        == "550e8400-e29b-41d4-a716-446655440000"
    )
    assert _safe_component("msg-1") == "msg-1"
    assert _safe_component("sess:123") == "sess:123"
    assert _safe_component("user@host") == "user@host"


def test_b13_safe_component_separator_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sep = SimpleNamespace(sep=":", altsep=None, splitdrive=os.path.splitdrive)
    monkeypatch.setattr("novakit.checkpoint_paths.os", SimpleNamespace(path=fake_sep))
    with pytest.raises(ValueError):
        _safe_component("a:b")

    fake_alt = SimpleNamespace(sep="~", altsep=":", splitdrive=os.path.splitdrive)
    monkeypatch.setattr("novakit.checkpoint_paths.os", SimpleNamespace(path=fake_alt))
    with pytest.raises(ValueError):
        _safe_component("a:b")


def test_b13_safe_component_absolute_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "is_absolute", lambda self: True)
    with pytest.raises(ValueError):
        _safe_component("plain")


def test_b13_is_within_root_resolve_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom(self: Path, *args: object, **kwargs: object) -> Path:
        raise OSError("boom")

    monkeypatch.setattr(Path, "resolve", _boom)
    assert _is_within_root(tmp_path / "root", tmp_path / "root" / "s1") is False


def test_b13_session_directory_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "root"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    keeper = other / "keep.txt"
    keeper.write_text("keep\n", encoding="utf-8")
    if not _try_symlink(root / "sess", other):
        pytest.skip("symlinks not supported")
    with pytest.raises(ValueError):
        _session_directory(root, "sess")
    store = CheckpointStore(root)
    with pytest.raises(ValueError):
        store.remove_session("sess")
    assert keeper.read_text(encoding="utf-8") == "keep\n"


def test_b13_checkpoint_directory_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "root"
    other = tmp_path / "other"
    session_dir = root / "s1"
    session_dir.mkdir(parents=True)
    other.mkdir()
    if not _try_symlink(session_dir / "c1", other):
        pytest.skip("symlinks not supported")
    with pytest.raises(ValueError):
        _checkpoint_directory(root, "s1", "c1")


def test_b13_recorder_directory_rejects_unsafe_ids(
    store: CheckpointStore,
) -> None:
    recorder = TurnRecorder(
        store=store, session_id="../x", checkpoint_id="m", label="l", workspace=""
    )
    with pytest.raises(ValueError):
        _ = recorder.directory


def test_b13_read_only_methods_reject_unsafe_ids(
    store: CheckpointStore,
) -> None:
    assert store.list_checkpoints("../x") == []
    assert store.session_paths("../x") == set()


def test_b13_destructive_methods_reject_unsafe_ids(
    store: CheckpointStore,
) -> None:
    with pytest.raises(ValueError):
        store.restore_files("../x", "msg-1")
    with pytest.raises(ValueError):
        store.restore_files("s1", "../y")
    with pytest.raises(ValueError):
        store.discard_checkpoints_from("../x", "msg-1")
    with pytest.raises(ValueError):
        store.discard_checkpoints_from("s1", "../y")
    store.prune_session("../x")


def test_b13_prune_missing_session_is_noop(store: CheckpointStore) -> None:
    store.prune_session("ghost")
    assert store.list_checkpoints("ghost") == []
    assert store.session_paths("ghost") == set()


def test_b13_prune_keeps_newest_checkpoints(tmp_path: Path) -> None:
    root = tmp_path / "root"
    session_dir = root / "s1"
    session_dir.mkdir(parents=True)
    total = MAX_CHECKPOINTS_PER_SESSION + 1
    for index in range(total):
        child = session_dir / f"c{index:02d}"
        child.mkdir()
        os.utime(child, (1000 + index, 1000 + index))
    store = CheckpointStore(root)

    store.prune_session("s1")

    remaining = [item for item in session_dir.iterdir() if item.is_dir()]
    assert len(remaining) == MAX_CHECKPOINTS_PER_SESSION
    assert not (session_dir / "c00").exists()
    assert (session_dir / f"c{total - 1:02d}").exists()


def test_b13_list_checkpoint_without_entries_file(
    tmp_path: Path, workspace: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    _plant_checkpoint(root, "s1", "msg-1", workspace, entries=None)
    store = CheckpointStore(root)

    summaries = store.list_checkpoints("s1")

    assert len(summaries) == 1
    assert summaries[0].files == 0
    assert store.session_paths("s1") == set()


def test_b13_read_entries_skips_blank_lines(tmp_path: Path, workspace: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    directory = _plant_checkpoint(root, "s1", "msg-1", workspace, entries=None)
    target = workspace / "a.txt"
    (directory / ENTRIES_FILENAME).write_text(
        "\n"
        + json.dumps({"path": str(target), "existed": True, "content": "old"})
        + "\n\n",
        encoding="utf-8",
    )
    store = CheckpointStore(root)

    assert store.session_paths("s1") == {str(target)}


def test_b13_restore_missing_file_reports_changed_since(
    tmp_path: Path, workspace: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    missing = workspace / "gone.txt"
    _plant_checkpoint(
        root,
        "s1",
        "msg-1",
        workspace,
        entries=[
            {
                "path": str(missing),
                "existed": True,
                "content": "old",
                "post_hash": "abc",
            }
        ],
    )
    store = CheckpointStore(root)

    report = store.restore_files("s1", "msg-1")

    assert report.skipped == [{"path": str(missing), "reason": "changed-since"}]


def test_b13_restore_write_failure_is_skipped(tmp_path: Path, workspace: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    blocker = workspace / "blocker"
    blocker.write_text("nope\n", encoding="utf-8")
    victim = workspace / "blocker" / "a.txt"
    _plant_checkpoint(
        root,
        "s1",
        "msg-1",
        workspace,
        entries=[
            {
                "path": str(victim),
                "existed": True,
                "content": "old",
                "post_hash": "x",
            }
        ],
    )
    store = CheckpointStore(root)

    report = store.restore_files("s1", "msg-1", force=True)

    assert len(report.skipped) == 1
    assert report.skipped[0]["path"] == str(victim)
    assert str(report.skipped[0]["reason"]).startswith("error:")


def test_b13_restore_keeps_nonempty_parent(
    store: CheckpointStore, workspace: Path
) -> None:
    _begin(store, workspace)
    target = workspace / "sub" / "new.txt"
    sibling = workspace / "sub" / "other.txt"
    target.parent.mkdir(parents=True)
    store.record_write(target, None, "hello\n")
    target.write_text("hello\n", encoding="utf-8")
    sibling.write_text("sibling\n", encoding="utf-8")

    report = store.restore_files("s1", "msg-1")

    assert report.deleted == [str(target)]
    assert not target.exists()
    assert sibling.exists()
    assert target.parent.exists()


def test_b13_remove_session_on_file_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    blocker = root / "s1"
    blocker.write_text("x", encoding="utf-8")
    store = CheckpointStore(root)

    with caplog.at_level(logging.ERROR, logger="novakit.checkpoints"):
        store.remove_session("s1")

    assert blocker.exists()
    assert any("Could not remove" in record.message for record in caplog.records)


def test_b13_record_write_failure_is_logged(
    tmp_path: Path, workspace: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    blocker = root / "s1" / "msg-1"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("I am a file, not a dir", encoding="utf-8")
    store = CheckpointStore(root)
    store.begin_turn("s1", "msg-1", "label", str(workspace))

    with caplog.at_level(logging.ERROR, logger="novakit.checkpoints"):
        store.record_write(workspace / "a.txt", None, "new\n")

    assert any("Checkpoint write failed" in record.message for record in caplog.records)


def test_b13_discard_skips_unsafe_stored_id(
    tmp_path: Path, workspace: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    _plant_checkpoint(
        root, "s1", "c1", workspace, entries=None, created_at=2, stored_id="../evil"
    )
    _plant_checkpoint(root, "s1", "c2", workspace, entries=None, created_at=1)
    store = CheckpointStore(root)

    with caplog.at_level(logging.WARNING, logger="novakit.checkpoints"):
        store.discard_checkpoints_from("s1", "c2")

    assert not (root / "s1" / "c2").exists()
    assert (root / "s1" / "c1").exists()
    assert any("unsafe id" in record.message for record in caplog.records)


class _StatWithFailingTime:
    st_mode = 0o40755

    @property
    def st_mtime_ns(self) -> int:
        raise OSError("boom")


def test_b13_list_uses_zero_tiebreak_on_stat_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = workspace / "a.txt"
    _plant_checkpoint(
        root,
        "s1",
        "msg-1",
        workspace,
        entries=[{"path": str(target), "existed": True, "content": "old"}],
    )
    store = CheckpointStore(root)
    monkeypatch.setattr(Path, "stat", lambda self, **_kwargs: _StatWithFailingTime())

    summaries = store.list_checkpoints("s1")

    assert [item.checkpoint_id for item in summaries] == ["msg-1"]
    assert summaries[0].files == 1


def test_b19_clear_recorder_stops_attribution(
    store: CheckpointStore, workspace: Path
) -> None:
    first = workspace / "a.txt"
    leaked = workspace / "leaked.txt"
    _begin(store, workspace)
    store.record_write(first, None, "first\n")
    first.write_text("first\n", encoding="utf-8")

    store.clear_current_recorder()
    assert store.current_recorder() is None
    store.record_write(leaked, None, "next-turn\n")

    assert store.session_paths("s1") == {str(first)}
    store.clear_current_recorder()


def test_b19_begin_turn_after_clear_records_new_checkpoint(
    store: CheckpointStore, workspace: Path
) -> None:
    _begin(store, workspace)
    store.clear_current_recorder()
    _begin(store, workspace, "msg-2")
    target = workspace / "b.txt"
    store.record_write(target, None, "second\n")

    assert store.session_paths("s1") == {str(target)}
    assert [item.checkpoint_id for item in store.list_checkpoints("s1")] == ["msg-2"]


def test_b19_double_begin_then_clear_leaves_no_recorder(
    store: CheckpointStore, workspace: Path
) -> None:
    _begin(store, workspace)
    _begin(store, workspace, "msg-2")
    store.clear_current_recorder()

    assert store.current_recorder() is None


def test_b19_crlf_disk_write_restores(store: CheckpointStore, workspace: Path) -> None:
    target = workspace / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    _begin(store, workspace)
    store.record_write(target, "old\n", "a\nb\n")
    target.write_bytes(b"a\r\nb\r\n")

    report = store.restore_files("s1", "msg-1")

    assert report.skipped == []
    assert report.restored == [str(target)]
    assert target.read_text(encoding="utf-8") == "old\n"


def test_b19_real_content_change_still_changed_since(
    store: CheckpointStore, workspace: Path
) -> None:
    target = workspace / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    _begin(store, workspace)
    store.record_write(target, "old\n", "a\nb\n")
    target.write_bytes(b"a\r\nCHANGED\r\n")

    report = store.restore_files("s1", "msg-1")

    assert report.restored == []
    assert report.skipped == [{"path": str(target), "reason": "changed-since"}]

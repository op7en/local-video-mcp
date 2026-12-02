from __future__ import annotations

import os
from pathlib import Path

import pytest

import video_mcp.cache as cache_module
from video_mcp.cache import CacheLayout, SourceFingerprint, replace_file
from video_mcp.store import JobStore


def _project(tmp_path: Path) -> Path:
    # Keep the artificial project component short so pytest's own descriptive
    # tmp_path names do not consume the Windows legacy path-length budget.  The
    # source path itself remains Unicode and contains spaces below.
    project = tmp_path / "project"
    project.mkdir()
    return project


def _source(project: Path, content: bytes = b"video-bytes") -> Path:
    folder = project / "Виео с пробелами"
    folder.mkdir()
    source = folder / "исходник №1.mp4"
    source.write_bytes(content)
    return source


def _store(project: Path) -> JobStore:
    database = project / ".analysis-cache" / "jobs.sqlite3"
    return JobStore(database, project_root=project)


def test_atomic_replace_retries_transient_windows_sharing_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "temporary.json"
    target = tmp_path / "source.json"
    source.write_text("new", encoding="utf-8")
    target.write_text("old", encoding="utf-8")
    real_replace = os.replace
    attempts = 0

    def flaky_replace(left: object, right: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            error = PermissionError("simulated Windows sharing violation")
            error.winerror = 32  # type: ignore[attr-defined]
            raise error
        real_replace(left, right)

    monkeypatch.setattr(cache_module.os, "replace", flaky_replace)
    monkeypatch.setattr(cache_module.time, "sleep", lambda _: None)

    replace_file(source, target)

    assert attempts == 3
    assert target.read_text(encoding="utf-8") == "new"


def test_source_fingerprint_is_absolute_unicode_and_stable(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project, "кадры".encode("utf-8"))

    first = SourceFingerprint.from_path(source)
    second = SourceFingerprint.from_path(source)

    assert first.path == source.resolve(strict=True)
    assert first.path.is_absolute()
    assert first.size == source.stat().st_size
    assert first.mtime_ns == source.stat().st_mtime_ns
    assert len(first.cache_key) == 64
    assert set(first.cache_key) <= set("0123456789abcdef")
    assert second == first
    assert first.still_matches_source()


def test_cache_key_invalidates_on_size_and_mtime_changes(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project, b"initial")
    initial = SourceFingerprint.from_path(source)

    with source.open("ab") as stream:
        stream.write(b"-larger")
    size_changed = SourceFingerprint.from_path(source)

    assert size_changed.size != initial.size
    assert size_changed.cache_key != initial.cache_key
    assert not initial.still_matches_source()

    stat = source.stat()
    os.utime(
        source,
        ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000),
    )
    mtime_changed = SourceFingerprint.from_path(source)

    assert mtime_changed.size == size_changed.size
    assert mtime_changed.mtime_ns != size_changed.mtime_ns
    assert mtime_changed.cache_key != size_changed.cache_key
    assert not size_changed.still_matches_source()


def test_cache_layout_rejects_paths_outside_project(tmp_path: Path) -> None:
    project = _project(tmp_path)
    layout = CacheLayout(project / ".analysis-cache", project_root=project)

    assert layout.root.is_relative_to(project.resolve())
    with pytest.raises(ValueError, match="inside the project"):
        CacheLayout(tmp_path / "outside-cache", project_root=project)

    outside_json = tmp_path / "outside.json"
    with pytest.raises(ValueError, match="inside the analysis cache"):
        layout.write_json(outside_json, {"unsafe": True})
    assert not outside_json.exists()


def test_cache_layout_atomically_round_trips_unicode_json(tmp_path: Path) -> None:
    project = _project(tmp_path)
    layout = CacheLayout(project / ".analysis-cache", project_root=project)
    entry = layout.entry("a" * 64)
    first_payload = {"path": "C:/Видео/файл.mp4", "segments": [1, 2]}
    second_payload = {"path": "C:/Видео/файл.mp4", "segments": [3]}

    written = layout.write_json(entry.metadata_path, first_payload)
    assert written == entry.metadata_path
    assert layout.read_json(entry.metadata_path) == first_payload

    layout.write_json(entry.metadata_path, second_payload)
    assert layout.read_json(entry.metadata_path) == second_payload
    assert not list(entry.root.rglob("*.tmp"))


def test_job_store_lifecycle_progress_chunks_and_terminal_state(
    tmp_path: Path,
) -> None:
    project = _project(tmp_path)
    source = _source(project)
    store = _store(project)
    cache_key = "b" * 64

    created = store.create(
        cache_key,
        source,
        mode="full",
        options={"language": "auto"},
        chunks_total=4,
    )
    assert created.status == "queued"
    assert created.progress == 0.0
    assert created.chunks_total == 4
    assert created.created_at == created.updated_at
    assert store.find_active(cache_key, mode="full") == created

    running = store.update(
        created.job_id,
        status="running",
        stage="transcript",
        progress=25,
        pid=os.getpid(),
        chunks_done=1,
        chunks_failed=0,
    )
    assert running.status == "running"
    assert running.progress == 25.0
    assert running.chunks_done == 1
    assert running.started_at is not None
    started_at = running.started_at

    progressed = store.update(
        created.job_id,
        status="running",
        progress=75,
        chunks_done=3,
        chunks_failed=1,
    )
    assert progressed.started_at == started_at

    completed = store.update(
        created.job_id,
        status="completed_with_errors",
        stage="completed",
        chunks_done=3,
        chunks_failed=1,
        result={"cache_key": cache_key},
    )
    assert completed.status == "completed_with_errors"
    assert completed.progress == 100.0
    assert completed.pid is None
    assert completed.finished_at is not None
    assert completed.result == {"cache_key": cache_key}
    assert store.find_active(cache_key, mode="full") is None
    # Partial/error results remain visible in history but are never reusable.
    assert store.find_latest_completed(cache_key, mode="full") is None


def test_job_store_cancellation_is_persistent(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project)
    store = _store(project)
    job = store.create("c" * 64, source)

    assert store.request_cancel(job.job_id)
    cancelling = store.get(job.job_id)
    assert cancelling is not None
    assert cancelling.status == "cancelling"
    assert cancelling.stage == "cancelling"
    assert cancelling.cancel_requested
    assert store.is_cancel_requested(job.job_id)

    cancelled = store.update(job.job_id, status="cancelled", stage="cancelled")
    assert cancelled.finished_at is not None
    assert not store.request_cancel(job.job_id)
    assert not store.is_cancel_requested("missing-job")


def test_job_store_reconciles_only_active_jobs(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project)
    store = _store(project)
    queued = store.create("d" * 64, source)
    running = store.create("e" * 64, source, status="running", stage="audio")
    cancelling = store.create("f" * 64, source)
    completed = store.create(
        "1" * 64,
        source,
        status="completed",
        stage="completed",
        cached=True,
    )
    assert store.request_cancel(cancelling.job_id)

    assert store.reconcile(reason="test restart") == 3

    queued_after = store.get(queued.job_id)
    running_after = store.get(running.job_id)
    cancelling_after = store.get(cancelling.job_id)
    completed_after = store.get(completed.job_id)
    assert queued_after is not None and queued_after.status == "interrupted"
    assert queued_after.error == "test restart"
    assert running_after is not None and running_after.status == "interrupted"
    assert running_after.pid is None
    assert cancelling_after is not None and cancelling_after.status == "cancelled"
    assert completed_after is not None and completed_after.status == "completed"
    assert store.list_active() == []


def test_worker_pid_update_cannot_resurrect_terminal_job(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project)
    store = _store(project)
    owner_id = "manager-one"
    queued = store.create(
        "2" * 64,
        source,
        mode="index",
        options={"language": "auto"},
        owner_id=owner_id,
        lease_seconds=30.0,
    )
    claimed = store.claim_queued(
        queued.job_id,
        owner_id,
        lease_seconds=30.0,
    )
    assert claimed is not None and claimed.status == "running"

    store.update(queued.job_id, status="completed", stage="completed")
    assert (
        store.set_worker_pid(
            queued.job_id,
            owner_id,
            os.getpid(),
            lease_seconds=30.0,
        )
        is None
    )
    final = store.get(queued.job_id)
    assert final is not None
    assert final.status == "completed"
    assert final.pid is None


def test_semantic_active_lookup_and_bounded_owned_queue(tmp_path: Path) -> None:
    project = _project(tmp_path)
    source = _source(project)
    store = _store(project)
    owner_id = "manager-one"

    first, reused_first = store.create_or_get_active(
        "3" * 64,
        source,
        mode="index",
        options={"language": "en", "force": False},
        owner_id=owner_id,
        lease_seconds=30.0,
    )
    second, reused_second = store.create_or_get_active(
        "3" * 64,
        source,
        mode="index",
        options={"language": "ru", "force": False},
        owner_id=owner_id,
        lease_seconds=30.0,
    )
    repeated, reused_repeated = store.create_or_get_active(
        "3" * 64,
        source,
        mode="index",
        options={"language": "en", "force": True},
        owner_id="manager-two",
        lease_seconds=30.0,
    )

    assert not reused_first
    assert not reused_second
    assert reused_repeated
    assert repeated.job_id == first.job_id
    assert second.job_id != first.job_id
    queued = store.list_queued_for_owner(owner_id, limit=1)
    assert len(queued) == 1

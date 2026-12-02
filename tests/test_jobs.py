from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any

import psutil
import pytest

from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
from video_mcp.jobs import JobManager
from video_mcp.store import JobStore


def _project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    project.mkdir()
    source = project / "Видео с прбелами" / "тест.mp4"
    source.parent.mkdir()
    source.write_bytes(b"fake video content")
    return project.resolve(), source.resolve()


def _settings(project: Path, *, model: str = "base") -> Settings:
    return Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        whisper_model=model,
        job_cancel_grace_seconds=0.2,
        max_index_workers=1,
    )


def _worker_factory(project: Path) -> Callable[[str], list[str]]:
    script = Path(__file__).with_name("fake_worker.py").resolve(strict=True)

    def command(job_id: str) -> list[str]:
        return [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(script),
            "--project-root",
            str(project),
            "--job-id",
            job_id,
        ]

    return command


def _manager(project: Path, settings: Settings) -> JobManager:
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)
    return JobManager(
        settings,
        layout,
        store,
        worker_command_factory=_worker_factory(project),
        scheduler_interval_seconds=0.02,
        recover_active_jobs=False,
    )


def _wait_for(
    manager: JobManager,
    job_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 8.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    deadline = time.monotonic() + timeout
    observations: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        status = manager.get_status(job_id)
        observations.append(status)
        if predicate(status):
            return status, observations
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach expected state: {observations[-1]}")


def _wait_until_pid_exits(pid: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return
        time.sleep(0.02)
    raise AssertionError(f"worker process {pid} is still alive")


@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf))
def test_transcription_job_rejects_nonfinite_ranges(
    tmp_path: Path,
    value: float,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project)
    manager = _manager(project, settings)
    try:
        with pytest.raises(ValueError, match="finite"):
            manager.start_transcription(source, start_seconds=value)
        with pytest.raises(ValueError, match="finite"):
            manager.start_transcription(source, end_seconds=value)
    finally:
        manager.shutdown(cancel_running=True)


def test_background_job_returns_quickly_progresses_completes_and_hits_cache(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project)
    manager = _manager(project, settings)
    try:
        started_at = time.perf_counter()
        started = manager.start_index(source, language="auto", transcribe=True)
        elapsed = time.perf_counter() - started_at

        assert elapsed < 0.5
        assert started["job_id"]
        assert started["status"] in {"queued", "running"}
        completed, observations = _wait_for(
            manager,
            started["job_id"],
            lambda status: status.get("status") == "completed",
        )

        assert completed["progress"] == 100.0
        assert completed["result"]["fake_worker"] is True
        assert any(
            observation.get("status") == "running"
            and 0.0 < observation.get("progress", 0.0) < 100.0
            for observation in observations
        )

        cache_started_at = time.perf_counter()
        cached = manager.start_index(source, language="auto", transcribe=True)
        cache_elapsed = time.perf_counter() - cache_started_at
        assert cache_elapsed < 0.5
        assert cached["job_id"] != started["job_id"]
        assert cached["status"] == "completed"
        assert cached["cached"] is True
        assert cached["cache_hit"] is True
        assert cached["stage"] == "cache_hit"
        assert cached["result"]["reused_job_id"] == started["job_id"]
    finally:
        manager.shutdown()


def test_cancellation_reaches_cancelled_and_terminates_worker(tmp_path: Path) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project, model="fake-delay:10")
    manager = _manager(project, settings)
    try:
        started = manager.start_index(source)
        running, _ = _wait_for(
            manager,
            started["job_id"],
            lambda status: status.get("status") == "running"
            and isinstance(status.get("pid"), int),
        )
        pid = int(running["pid"])
        assert psutil.pid_exists(pid)

        cancelled = manager.cancel(started["job_id"])
        assert cancelled["status"] == "cancelled"
        assert cancelled["cancelled_now"] is True
        assert cancelled["cancel_requested"] is True
        assert cancelled["pid"] is None
        _wait_until_pid_exits(pid)
    finally:
        manager.shutdown()


def test_semantic_settings_participate_in_index_and_transcript_cache_identity(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    base_settings = _settings(project)
    manager = _manager(project, base_settings)
    try:
        index_started = manager.start_index(source)
        index_completed, _ = _wait_for(
            manager,
            index_started["job_id"],
            lambda status: status.get("status") == "completed",
        )
        transcript_started = manager.start_transcription(source)
        transcript_completed, _ = _wait_for(
            manager,
            transcript_started["job_id"],
            lambda status: status.get("status") == "completed",
        )
    finally:
        manager.shutdown()

    expected_index_options = {
        "transcription_chunk_seconds",
        "transcription_overlap_seconds",
        "scene_sample_count",
        "scene_detection_enabled",
        "scene_threshold",
        "thumbnail_width",
        "audio_silence_threshold_db",
        "audio_silence_min_seconds",
        "audio_activity_window_seconds",
    }
    assert expected_index_options <= set(index_completed["options"])
    assert {
        "transcription_chunk_seconds",
        "transcription_overlap_seconds",
    } <= set(transcript_completed["options"])

    # Stop the scheduler before enqueueing invalidation cases so their initial
    # state remains observably queued and no child process is started.
    stopped_manager = _manager(project, base_settings)
    stopped_manager.shutdown(cancel_running=False)

    unchanged_index = stopped_manager.start_index(source)
    unchanged_transcript = stopped_manager.start_transcription(source)
    assert unchanged_index["cache_hit"] is True
    assert unchanged_index["result"]["reused_job_id"] == index_started["job_id"]
    assert unchanged_transcript["cache_hit"] is True
    assert (
        unchanged_transcript["result"]["reused_job_id"]
        == transcript_started["job_id"]
    )

    index_changes: dict[str, object] = {
        "transcription_chunk_seconds": 240.0,
        "transcription_overlap_seconds": 9.0,
        "scene_sample_count": 60,
        "scene_detection_enabled": False,
        "scene_threshold": 0.55,
        "thumbnail_width": 640,
        "audio_silence_threshold_db": -30.0,
        "audio_silence_min_seconds": 1.2,
        "audio_activity_window_seconds": 7.0,
    }
    for field, value in index_changes.items():
        stopped_manager.settings = replace(base_settings, **{field: value})
        queued = stopped_manager.start_index(source)
        assert queued["status"] == "queued", field
        assert queued["cached"] is False, field
        assert "cache_hit" not in queued, field
        assert queued["options"][field] == value, field

    for field, value in {
        "transcription_chunk_seconds": 240.0,
        "transcription_overlap_seconds": 9.0,
    }.items():
        stopped_manager.settings = replace(base_settings, **{field: value})
        queued = stopped_manager.start_transcription(source)
        assert queued["status"] == "queued", field
        assert queued["cached"] is False, field
        assert "cache_hit" not in queued, field
        assert queued["options"][field] == value, field


def test_abnormal_worker_exit_becomes_failed_without_stopping_manager(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project, model="fake-exit:7")
    manager = _manager(project, settings)
    try:
        started = manager.start_index(source)
        failed, _ = _wait_for(
            manager,
            started["job_id"],
            lambda status: status.get("status") == "failed",
        )
        assert failed["stage"] == "worker_exit"
        assert "code 7" in failed["error"]
        assert failed["pid"] is None
        assert manager.list_jobs(limit=10)[0]["job_id"] == started["job_id"]
        assert manager._scheduler.is_alive()
    finally:
        manager.shutdown()


def test_shutdown_cancels_jobs_and_cleans_child_processes(tmp_path: Path) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project, model="fake-delay:10")
    manager = _manager(project, settings)
    started = manager.start_index(source)
    running, _ = _wait_for(
        manager,
        started["job_id"],
        lambda status: status.get("status") == "running"
        and isinstance(status.get("pid"), int),
    )
    pid = int(running["pid"])

    manager.shutdown(cancel_running=True)

    _wait_until_pid_exits(pid)
    final = manager.get_status(started["job_id"])
    assert final["status"] == "cancelled"
    assert final["pid"] is None
    assert not manager._scheduler.is_alive()


def test_partial_failed_or_corrupt_transcript_is_not_a_job_cache_hit(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project)
    manager = _manager(project, settings)
    try:
        started = manager.start_index(source)
        completed, _ = _wait_for(
            manager,
            started["job_id"],
            lambda status: status.get("status") == "completed",
        )
    finally:
        manager.shutdown()

    stopped = _manager(project, settings)
    stopped.shutdown(cancel_running=False)
    fingerprint, entry = stopped.layout.for_source(source)
    valid_manifest = stopped.layout.read_json(entry.transcript_manifest_path)
    assert isinstance(valid_manifest, dict)
    assert valid_manifest["fingerprint"] == fingerprint.cache_key

    def assert_reanalysis_queued() -> None:
        queued = stopped.start_index(source)
        assert queued["status"] == "queued"
        assert queued["cached"] is False
        assert "cache_hit" not in queued
        stopped.store.update(
            queued["job_id"],
            status="cancelled",
            stage="cancelled",
        )

    stopped.store.update(
        completed["job_id"],
        status="completed_with_errors",
        stage="completed_with_errors",
    )
    assert_reanalysis_queued()
    stopped.store.update(
        completed["job_id"],
        status="completed",
        stage="completed",
    )

    partial_manifest = dict(valid_manifest)
    partial_manifest.update(
        status="partial",
        completed_chunks=0,
        failed_chunks=1,
    )
    stopped.layout.write_json(entry.transcript_manifest_path, partial_manifest)
    assert_reanalysis_queued()

    entry.transcript_manifest_path.write_text("{broken", encoding="utf-8")
    assert_reanalysis_queued()

    mismatched_manifest = dict(valid_manifest)
    mismatched_manifest["chunk_seconds"] = (
        float(valid_manifest["chunk_seconds"]) + 60.0
    )
    stopped.layout.write_json(entry.transcript_manifest_path, mismatched_manifest)
    assert_reanalysis_queued()


def test_active_semantic_dedup_finds_matching_job_not_only_newest(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project)
    manager = _manager(project, settings)
    manager.shutdown(cancel_running=False)

    english = manager.start_index(source, language="en")
    russian = manager.start_index(source, language="ru")
    english_again = manager.start_index(source, language="en", force=True)

    assert english["job_id"] != russian["job_id"]
    assert english_again["job_id"] == english["job_id"]
    assert english_again["reused_active_job"] is True


def test_worker_spawn_failure_is_persisted_and_scheduler_survives(
    tmp_path: Path,
) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project)
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)
    manager = JobManager(
        settings,
        layout,
        store,
        worker_command_factory=lambda _job_id: [project / "missing-worker.exe"],
        scheduler_interval_seconds=0.02,
        recover_active_jobs=False,
    )
    try:
        started = manager.start_index(source)
        failed, _ = _wait_for(
            manager,
            started["job_id"],
            lambda status: status.get("status") == "failed",
        )
        assert failed["stage"] == "worker_spawn"
        assert "could not be started" in failed["error"].lower()
        assert manager._scheduler.is_alive()
    finally:
        manager.shutdown()


def test_second_manager_does_not_kill_live_leased_worker(tmp_path: Path) -> None:
    project, source = _project(tmp_path)
    settings = _settings(project, model="fake-delay:10")
    first = _manager(project, settings)
    second: JobManager | None = None
    try:
        started = first.start_index(source)
        running, _ = _wait_for(
            first,
            started["job_id"],
            lambda status: status.get("status") == "running"
            and isinstance(status.get("pid"), int),
        )
        pid = int(running["pid"])
        first_owner = running["owner_id"]

        layout = CacheLayout.from_settings(settings)
        second = JobManager(
            settings,
            layout,
            JobStore(layout.database_path, project_root=project),
            worker_command_factory=_worker_factory(project),
            scheduler_interval_seconds=0.02,
            recover_active_jobs=True,
        )
        time.sleep(0.2)
        after = first.get_status(started["job_id"])
        assert after["status"] == "running"
        assert after["owner_id"] == first_owner
        assert psutil.pid_exists(pid)

        second.shutdown(cancel_running=True)
        second = None
        after_second_shutdown = first.get_status(started["job_id"])
        assert after_second_shutdown["status"] == "running"
        assert psutil.pid_exists(pid)
    finally:
        if second is not None:
            second.shutdown(cancel_running=True)
        try:
            first.cancel(started["job_id"])
        except (KeyError, UnboundLocalError):
            pass
        first.shutdown()



def test_expired_lease_orphan_worker_is_adopted_and_completes(tmp_path: Path) -> None:
    """Verify orphan adoption still works after P0.2 scoped Win32 Job Objects."""

    project, source = _project(tmp_path)
    settings = _settings(project, model="fake-delay:1.5")
    first = _manager(project, settings)
    second: JobManager | None = None
    try:
        started = first.start_index(source)
        running, _ = _wait_for(
            first,
            started["job_id"],
            lambda status: status.get("status") == "running"
            and isinstance(status.get("pid"), int),
        )
        pid = int(running["pid"])
        first_owner = running["owner_id"]

        # Simulate prior MCP instance disappearing without cancelling its live worker.
        first.shutdown(cancel_running=False)
        assert psutil.pid_exists(pid)

        # Expire the prior instance's lease in SQLite so a new instance adopts it.
        layout = CacheLayout.from_settings(settings)
        store = JobStore(layout.database_path, project_root=project)
        store.update(started["job_id"], lease_expires_at="2000-01-01T00:00:00.000Z")

        second = JobManager(
            settings,
            layout,
            store,
            worker_command_factory=_worker_factory(project),
            scheduler_interval_seconds=0.02,
            recover_active_jobs=True,
        )
        adopted = second.get_status(started["job_id"])
        assert adopted["owner_id"] != first_owner
        assert adopted["owner_id"] == second._instance_id

        completed, _ = _wait_for(
            second,
            started["job_id"],
            lambda status: status.get("status") == "completed",
            timeout=10.0,
        )
        assert completed["status"] == "completed"
        assert completed["progress"] == 100.0
    finally:
        if second is not None:
            second.shutdown(cancel_running=True)
        first.shutdown(cancel_running=False)

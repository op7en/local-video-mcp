from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Any

import psutil
import pytest

from video_mcp.cache import CacheLayout, SourceFingerprint
from video_mcp.config import Settings
from video_mcp.jobs import JobManager
from video_mcp.media import MediaAnalyzer
from video_mcp.store import JobStore
from video_mcp.subprocesses import CommandResult, SubprocessRunner
from video_mcp import worker


def test_update_if_active_cannot_overwrite_terminal_cancelled_job(tmp_path: Path) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    store = JobStore(project / ".analysis-cache" / "jobs.sqlite3", project_root=project)
    job = store.create("a" * 64, source, mode="index", status="running", stage="metadata")

    assert store.request_cancel(job.job_id)
    assert store.update_if_active(
        job.job_id,
        status="cancelled",
        stage="cancelled",
        pid=None,
        allow_when_cancelling=True,
    ) is not None

    # A stale worker progress/completion update must NOT resurrect or overwrite cancelled.
    assert store.update_if_active(job.job_id, status="running", stage="audio", progress=50.0) is None
    assert store.update_if_active(job.job_id, status="completed", stage="completed", progress=100.0) is None
    assert store.update_if_active(job.job_id, status="failed", stage="failed", error="late crash") is None

    final = store.get(job.job_id)
    assert final is not None
    assert final.status == "cancelled"
    assert final.stage == "cancelled"
    assert final.error is None


def test_update_if_active_blocks_completion_when_cancel_requested(tmp_path: Path) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    store = JobStore(project / ".analysis-cache" / "jobs.sqlite3", project_root=project)
    job = store.create("b" * 64, source, mode="index", status="running", stage="transcription")
    assert store.request_cancel(job.job_id)

    # Worker racing to mark completed after cancel_requested=1 must be rejected.
    assert store.update_if_active(job.job_id, status="completed", stage="completed", progress=100.0) is None
    current = store.get(job.job_id)
    assert current is not None
    assert current.status == "cancelling"


def test_cancel_monitor_reuses_connection_and_tolerates_transient_sqlite_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    store = JobStore(project / ".analysis-cache" / "jobs.sqlite3", project_root=project)
    job = store.create("c" * 64, source, mode="index", status="running")

    connect_calls = 0
    real_connect = sqlite3.connect

    def counting_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counting_connect)

    with store.cancel_monitor(job.job_id, min_interval_seconds=0.01) as monitor:
        for _ in range(10):
            assert monitor() is False
            time.sleep(0.015)
        assert connect_calls == 1, f"Expected 1 reused SQLite connection, got {connect_calls}"

        # Simulate 2 transient OperationalErrors -> must NOT falsely report cancelled.
        failures = {"count": 0}
        original_query = monitor._query_flag

        def flaky_query() -> bool:
            failures["count"] += 1
            if failures["count"] <= 2:
                raise sqlite3.OperationalError("database is locked")
            return original_query()

        monkeypatch.setattr(monitor, "_query_flag", flaky_query)
        time.sleep(0.02)
        assert monitor() is False
        time.sleep(0.02)
        assert monitor() is False
        time.sleep(0.02)
        assert monitor() is False  # recovers on 3rd call

        # Persistent failure beyond threshold must raise instead of returning True.
        def broken_query() -> bool:
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(monitor, "_query_flag", broken_query)
        with pytest.raises(RuntimeError, match="cancel"):
            for _ in range(5):
                time.sleep(0.015)
                monitor()


def test_subprocess_runner_propagates_cancel_channel_error_and_stops_child() -> None:
    runner = SubprocessRunner(poll_interval_seconds=0.02, terminate_grace_seconds=0.2)
    started = time.perf_counter()

    def broken_cancel() -> bool:
        if time.perf_counter() - started >= 0.08:
            raise RuntimeError("cancel channel unavailable")
        return False

    with pytest.raises(RuntimeError, match="cancel channel unavailable"):
        runner.run(
            [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
            timeout_seconds=5.0,
            cancel_requested=broken_cancel,
        )


def test_windows_job_object_kills_grandchild_on_timeout_without_psutil_storm(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Windows Job Object test")
    grandchild_pid_path = tmp_path / "gc.pid"
    gc_script = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='ascii'); "
        "time.sleep(15)"
    )
    parent_script = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-B', '-c', sys.argv[1], sys.argv[2]]); "
        "time.sleep(0.2)"
    )
    runner = SubprocessRunner(poll_interval_seconds=0.05, terminate_grace_seconds=0.2)
    result = runner.run(
        [sys.executable, "-B", "-c", parent_script, gc_script, str(grandchild_pid_path)],
        timeout_seconds=5.0,
    )
    assert result.timed_out
    assert grandchild_pid_path.is_file(), "Grandchild did not start before timeout"
    gc_pid = int(grandchild_pid_path.read_text(encoding="ascii"))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and psutil.pid_exists(gc_pid):
        time.sleep(0.02)
    assert not psutil.pid_exists(gc_pid), "Job Object failed to terminate grandchild"


def test_job_manager_cancel_does_not_block_concurrent_start_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import video_mcp.jobs as jobs_module

    project = (tmp_path / "project").resolve()
    project.mkdir()
    src1 = project / "v1.mp4"
    src2 = project / "v2.mp4"
    src1.write_bytes(b"one")
    src2.write_bytes(b"two")

    settings = Settings(project_root=project, cache_dir=project / ".analysis-cache", job_cancel_grace_seconds=0.5)
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)
    manager = JobManager(
        settings,
        layout,
        store,
        worker_command_factory=lambda jid: [sys.executable, "-B", "-c", "import time; time.sleep(30)", jid],
        scheduler_interval_seconds=0.02,
        recover_active_jobs=False,
    )
    try:
        j1 = manager.start_index(src1, transcribe=False)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = manager.get_status(j1["job_id"])
            if st.get("status") == "running" and st.get("pid"):
                break
            time.sleep(0.02)

        in_terminate = threading.Event()
        release_terminate = threading.Event()
        real_terminate = jobs_module.terminate_process_tree

        def slow_terminate(*args: Any, **kwargs: Any) -> bool:
            in_terminate.set()
            release_terminate.wait(timeout=3.0)
            return real_terminate(*args, **kwargs)

        monkeypatch.setattr(jobs_module, "terminate_process_tree", slow_terminate)

        cancel_result: dict[str, Any] = {}
        t = threading.Thread(target=lambda: cancel_result.update(manager.cancel(j1["job_id"])))
        t.start()
        assert in_terminate.wait(timeout=3.0)

        # While cancel() is waiting on process termination, start_index MUST NOT block!
        t0 = time.perf_counter()
        j2 = manager.start_index(src2, transcribe=False)
        elapsed = time.perf_counter() - t0
        release_terminate.set()
        t.join(timeout=5.0)

        assert elapsed < 0.5, f"start_index was blocked by cancel() for {elapsed:.2f}s"
        assert j2["job_id"] != j1["job_id"]
        assert cancel_result["status"] == "cancelled"
    finally:
        manager.shutdown(cancel_running=True)


def test_partial_contact_sheet_uses_unique_temp_filenames(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        thumbnail_width=160,
    )
    layout = CacheLayout.from_settings(settings)

    class _AlwaysFailSecondFrame:
        def __init__(self) -> None:
            self.delegate = SubprocessRunner(poll_interval_seconds=0.02)

        def run(self, argv: Any, **kwargs: Any) -> CommandResult:
            cmd = tuple(os.fspath(x) for x in argv)
            if "-frames:v" in cmd and "-ss" in cmd:
                ts = float(cmd[cmd.index("-ss") + 1])
                if ts > 3.0:
                    return CommandResult(cmd, 1, "", "simulated error", 0.001, 0)
            return self.delegate.run(argv, **kwargs)

    analyzer = MediaAnalyzer(settings, layout, _AlwaysFailSecondFrame())
    first = analyzer.contact_sheet(synthetic_video, start_seconds=1.0, end_seconds=5.0, frame_count=2, columns=2)
    second = analyzer.contact_sheet(synthetic_video, start_seconds=1.0, end_seconds=5.0, frame_count=2, columns=2)

    assert first.is_file() and second.is_file()
    assert first != second, "Partial contact sheets must not collide on the same deterministic temp filename"


def test_job_store_creates_backup_before_schema_migration(tmp_path: Path) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    db_path = project / ".analysis-cache" / "jobs.sqlite3"
    db_path.parent.mkdir(parents=True)

    # Create a legacy pre-migration DB missing semantic_key column.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                cache_key TEXT NOT NULL,
                source TEXT NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0,
                pid INTEGER,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                cached INTEGER NOT NULL DEFAULT 0,
                chunks_total INTEGER NOT NULL DEFAULT 0,
                chunks_done INTEGER NOT NULL DEFAULT 0,
                chunks_failed INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                options_json TEXT NOT NULL DEFAULT '{}',
                result_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO jobs (job_id, cache_key, source, mode, status, stage, created_at, updated_at) "
            "VALUES ('old-1', ?, 'C:\\\\v.mp4', 'index', 'completed', 'completed', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            ("f" * 64,),
        )
        conn.commit()

    store = JobStore(db_path, project_root=project)
    backups = list(db_path.parent.glob("jobs.sqlite3.bak-*"))
    assert backups, "Expected automatic SQLite backup before schema migration"
    migrated = store.get("old-1")
    assert migrated is not None and migrated.status == "completed"

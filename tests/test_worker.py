from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from video_mcp.cache import CacheLayout, SourceFingerprint, atomic_write_json
from video_mcp.config import Settings
from video_mcp.store import JobRecord, JobStore
from video_mcp import worker


@dataclass(slots=True)
class WorkerContext:
    project: Path
    source: Path
    settings: Settings
    layout: CacheLayout
    store: JobStore
    job: JobRecord


def _context(
    tmp_path: Path,
    *,
    mode: str = "index",
    options: dict[str, Any] | None = None,
) -> WorkerContext:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "Видео для теста" / "исходник.mp4"
    source.parent.mkdir()
    source.write_bytes(b"synthetic source identity")
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        transcription_chunk_seconds=60.0,
        transcription_overlap_seconds=2.0,
    )
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)
    fingerprint = SourceFingerprint.from_path(source)
    job = store.create(
        fingerprint.cache_key,
        source,
        mode=mode,
        options=options or {"language": "auto", "transcribe": True},
    )
    return WorkerContext(project, source, settings, layout, store, job)


class SuccessfulAnalyzer:
    """MediaAnalyzer replacement that only creates small JSON artifacts."""

    def __init__(self, settings: Settings, layout: CacheLayout, runner: Any) -> None:
        self.layout = layout

    def get_video_info(self, path: Path, **_: Any) -> dict[str, Any]:
        _, entry = self.layout.for_source(path)
        payload = {"duration_seconds": 120.0, "has_audio": True}
        self.layout.write_json(entry.metadata_path, payload)
        return payload

    def build_scene_index(
        self,
        path: Path,
        *,
        progress: Callable[[int, int], None] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        if progress is not None:
            progress(1, 2)
            progress(2, 2)
        _, entry = self.layout.for_source(path)
        payload = {"representative_timestamps": [10.0, 90.0]}
        self.layout.write_json(entry.scene_index_path, payload)
        return payload

    def analyze_audio(self, path: Path, **_: Any) -> dict[str, Any]:
        _, entry = self.layout.for_source(path)
        payload = {"speech_intervals": [], "errors": []}
        self.layout.write_json(entry.audio_activity_path, payload)
        return payload


def _manifest_path(cache: Any, source: Path) -> Path:
    if hasattr(cache, "for_source"):
        _, entry = cache.for_source(source)
        return Path(entry.transcript_manifest_path)
    return Path(cache.transcript_manifest_path)


def _successful_transcript(
    path: Path,
    cache: Any,
    settings: Settings,
    runner: Any,
    *,
    start_seconds: float,
    end_seconds: float,
    language: str,
    progress: Callable[[dict[str, Any]], None],
    cancel_check: Callable[[], bool],
) -> dict[str, Any]:
    del settings, runner, language, cancel_check
    progress(
        {
            "stage": "chunk_completed",
            "processed_chunks": 1,
            "completed_chunks": 1,
            "failed_chunks": 0,
            "total_chunks": 1,
        }
    )
    manifest = {
        "status": "completed",
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "total_chunks": 1,
        "processed_chunks": 1,
        "completed_chunks": 1,
        "failed_chunks": 0,
        "segments": [],
    }
    atomic_write_json(_manifest_path(cache, path), manifest)
    return manifest


def test_transcription_progress_uses_cumulative_counts_without_double_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(
        tmp_path,
        mode="transcribe",
        options={
            "start_seconds": 0.0,
            "end_seconds": 120.0,
            "language": "auto",
        },
    )
    observed_after_repeat: dict[str, Any] = {}

    def cumulative_transcript(
        path: Path,
        cache: Any,
        settings: Settings,
        runner: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del settings, runner
        progress = kwargs["progress"]
        completed_payload = {
            "stage": "chunk_completed",
            "processed_chunks": 1,
            "completed_chunks": 1,
            "failed_chunks": 0,
            "total_chunks": 3,
        }
        failed_payload = {
            "stage": "chunk_failed",
            "processed_chunks": 2,
            "completed_chunks": 1,
            "failed_chunks": 1,
            "total_chunks": 3,
        }
        progress(completed_payload)
        progress(failed_payload)
        # Progress payloads are cumulative snapshots; receiving the same
        # snapshot twice must be idempotent rather than counting another error.
        progress(failed_payload)
        current = context.store.get(context.job.job_id)
        assert current is not None
        observed_after_repeat.update(current.to_dict())

        final_payload = {
            "stage": "partial",
            "processed_chunks": 3,
            "completed_chunks": 2,
            "failed_chunks": 1,
            "total_chunks": 3,
        }
        progress(final_payload)
        manifest = {
            "status": "partial",
            "start_seconds": kwargs["start_seconds"],
            "end_seconds": kwargs["end_seconds"],
            "total_chunks": 3,
            "processed_chunks": 3,
            "completed_chunks": 2,
            "failed_chunks": 1,
            "segments": [],
        }
        atomic_write_json(_manifest_path(cache, path), manifest)
        return manifest

    monkeypatch.setattr(worker, "MediaAnalyzer", SuccessfulAnalyzer)
    monkeypatch.setattr(worker, "transcribe_chunks", cumulative_transcript)

    worker.run_job(
        context.settings,
        context.layout,
        context.store,
        context.job.job_id,
    )

    assert observed_after_repeat["chunks_total"] == 3
    assert observed_after_repeat["chunks_done"] == 1
    assert observed_after_repeat["chunks_failed"] == 1
    assert observed_after_repeat["progress"] == pytest.approx(35.0 + 64.0 * 2 / 3)
    final = context.store.get(context.job.job_id)
    assert final is not None
    assert final.status == "completed_with_errors"
    assert final.chunks_done == 2
    assert final.chunks_failed == 1


def test_partial_range_manifest_is_preserved_and_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(
        tmp_path,
        mode="transcribe",
        options={
            "start_seconds": 15.0,
            "end_seconds": 45.0,
            "language": "ru",
        },
    )
    monkeypatch.setattr(worker, "MediaAnalyzer", SuccessfulAnalyzer)
    monkeypatch.setattr(worker, "transcribe_chunks", _successful_transcript)

    worker.run_job(
        context.settings,
        context.layout,
        context.store,
        context.job.job_id,
    )

    finished = context.store.get(context.job.job_id)
    assert finished is not None and finished.status == "completed"
    manifest_path = Path(finished.result["transcript_manifest_path"])
    assert manifest_path.is_file()
    assert "ranges" in manifest_path.parts
    assert manifest_path != context.layout.for_source(context.source)[1].transcript_manifest_path
    manifest = context.layout.read_json(manifest_path)
    assert manifest["start_seconds"] == 15.0
    assert manifest["end_seconds"] == 45.0


def test_component_failures_are_isolated_and_job_finishes_with_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    calls: list[str] = []

    class FailingComponentsAnalyzer(SuccessfulAnalyzer):
        def build_scene_index(self, path: Path, **kwargs: Any) -> dict[str, Any]:
            del path, kwargs
            calls.append("scene")
            raise RuntimeError("scene unavailable")

        def analyze_audio(self, path: Path, **kwargs: Any) -> dict[str, Any]:
            del path, kwargs
            calls.append("audio")
            return {"errors": ["audio partial"]}

    def failed_transcript(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        calls.append("transcript")
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(worker, "MediaAnalyzer", FailingComponentsAnalyzer)
    monkeypatch.setattr(worker, "transcribe_chunks", failed_transcript)

    worker.run_job(
        context.settings,
        context.layout,
        context.store,
        context.job.job_id,
    )

    finished = context.store.get(context.job.job_id)
    assert finished is not None
    assert finished.status == "completed_with_errors"
    assert calls == ["scene", "audio", "transcript"]
    assert [item["component"] for item in finished.result["errors"]] == [
        "scene_index",
        "audio_activity",
        "transcript",
    ]
    assert "scene unavailable" in finished.error
    assert "audio partial" in finished.error
    assert "backend unavailable" in finished.error


def test_partial_scene_errors_are_reflected_in_final_job_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)

    class PartialSceneAnalyzer(SuccessfulAnalyzer):
        def build_scene_index(self, path: Path, **kwargs: Any) -> dict[str, Any]:
            payload = super().build_scene_index(path, **kwargs)
            payload["errors"] = [
                {"timestamp_seconds": 60.0, "error": "one thumbnail failed"}
            ]
            _, entry = self.layout.for_source(path)
            self.layout.write_json(entry.scene_index_path, payload)
            return payload

    monkeypatch.setattr(worker, "MediaAnalyzer", PartialSceneAnalyzer)
    monkeypatch.setattr(worker, "transcribe_chunks", _successful_transcript)

    worker.run_job(
        context.settings,
        context.layout,
        context.store,
        context.job.job_id,
    )

    finished = context.store.get(context.job.job_id)
    assert finished is not None
    assert finished.status == "completed_with_errors"
    assert finished.result["errors"][0]["component"] == "scene_index"
    assert "one thumbnail failed" in finished.result["errors"][0]["error"]


def test_main_persists_cancelled_state_and_keeps_partial_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(
        tmp_path,
        mode="transcribe",
        options={
            "start_seconds": 10.0,
            "end_seconds": 50.0,
            "language": "auto",
        },
    )

    def cancelled_transcript(path: Path, cache: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args
        manifest = {
            "status": "cancelled",
            "start_seconds": kwargs["start_seconds"],
            "end_seconds": kwargs["end_seconds"],
            "total_chunks": 3,
            "processed_chunks": 1,
            "completed_chunks": 1,
            "failed_chunks": 0,
            "segments": [],
        }
        atomic_write_json(_manifest_path(cache, path), manifest)
        raise worker.TranscriptionCancelled("test cancellation")

    monkeypatch.setattr(worker, "MediaAnalyzer", SuccessfulAnalyzer)
    monkeypatch.setattr(worker, "transcribe_chunks", cancelled_transcript)
    monkeypatch.setattr(
        worker,
        "Settings",
        SimpleNamespace(from_env=lambda *_: context.settings),
    )
    monkeypatch.setattr(worker, "_configure_logging", lambda *_: None)

    exit_code = worker.main(
        ["--project-root", str(context.project), "--job-id", context.job.job_id]
    )

    assert exit_code == 2
    cancelled = context.store.get(context.job.job_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert cancelled.finished_at is not None
    entry = context.layout.for_source(context.source)[1]
    range_manifests = list((entry.transcript_dir / "ranges").glob("*/manifest.json"))
    assert len(range_manifests) == 1
    assert context.layout.read_json(range_manifests[0])["status"] == "cancelled"


def test_main_persists_failed_state_for_critical_metadata_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)

    class MetadataFailureAnalyzer(SuccessfulAnalyzer):
        def get_video_info(self, path: Path, **kwargs: Any) -> dict[str, Any]:
            del path, kwargs
            raise RuntimeError("metadata probe failed")

    monkeypatch.setattr(worker, "MediaAnalyzer", MetadataFailureAnalyzer)
    monkeypatch.setattr(
        worker,
        "Settings",
        SimpleNamespace(from_env=lambda *_: context.settings),
    )
    monkeypatch.setattr(worker, "_configure_logging", lambda *_: None)

    exit_code = worker.main(
        ["--project-root", str(context.project), "--job-id", context.job.job_id]
    )

    assert exit_code == 1
    failed = context.store.get(context.job.job_id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.stage == "failed"
    assert "metadata probe failed" in failed.error

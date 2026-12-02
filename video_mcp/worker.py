"""Isolated background worker entry point.

This module never speaks MCP.  It writes progress to SQLite and artifacts to
the project-local analysis cache, so a media/Whisper failure cannot terminate
the MCP transport process.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from .audio_qa import AudioQAAnalyzer, AudioQACancelledError
from .cache import CacheLayout, SourceFingerprint
from .config import Settings
from .deepfilter import DeepFilterNetCancelledError
from .media import MediaAnalyzer, MediaCancelledError
from .resources import apply_process_qos, check_resource_preflight, detect_power_state
from .store import JobStore
from .subprocesses import SubprocessRunner
from .transcription import TranscriptionCancelled, transcribe_chunks
from .voice_enhance import VoiceEnhanceCancelledError, VoiceEnhancer


LOGGER = logging.getLogger(__name__)


class JobCancelled(RuntimeError):
    """Internal control flow used after a persisted cancellation request."""


def _bounded_error(error: BaseException, limit: int = 4000) -> str:
    text = " ".join(str(error).split()) or type(error).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _bounded_component_errors(value: Any, limit: int = 4000) -> str:
    """Flatten a component's persisted error list without growing job rows."""

    if isinstance(value, (list, tuple)):
        raw = "; ".join(map(str, value))
    else:
        raw = str(value)
    text = " ".join(raw.split()) or "Unknown component error"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _range_cache_adapter(
    entry: Any,
    *,
    start_seconds: float,
    end_seconds: float,
    language: str,
    backend: str,
    model: str,
    chunk_seconds: float,
    overlap_seconds: float,
) -> Any:
    payload = json.dumps(
        {
            "start": round(start_seconds, 6),
            "end": round(end_seconds, 6),
            "language": language,
            "backend": backend,
            "model": model,
            "chunk_seconds": round(float(chunk_seconds), 6),
            "overlap_seconds": round(float(overlap_seconds), 6),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = sha256(payload).hexdigest()[:20]
    transcript_dir = Path(entry.transcript_dir) / "ranges" / key
    return SimpleNamespace(
        transcript_dir=transcript_dir,
        transcript_manifest_path=transcript_dir / "manifest.json",
        transcript_chunks_dir=Path(entry.transcript_chunks_dir),
        temp_dir=Path(entry.temp_dir),
    )


def run_job(
    settings: Settings,
    layout: CacheLayout,
    store: JobStore,
    job_id: str,
) -> None:
    job = store.get(job_id)
    if job is None:
        raise KeyError(f"Unknown job: {job_id}")
    source = Path(job.source)
    fingerprint = SourceFingerprint.from_path(
        source,
        allowed_roots=settings.allowed_source_roots,
        require_allowed_roots=settings.require_allowed_roots,
    )
    if fingerprint.cache_key != job.cache_key:
        raise RuntimeError("Source changed before the worker started")
    _, entry = layout.for_source(source)
    power = detect_power_state(settings)
    qos = apply_process_qos(power.effective_mode)
    LOGGER.info(
        "Worker %s power=%s threads=%s qos=%s",
        job_id,
        power.effective_mode,
        power.cpu_threads,
        qos.get("priority"),
    )
    check_resource_preflight(
        layout.root,
        min_free_ram_mb=settings.min_free_ram_mb,
        min_free_disk_mb=settings.min_free_disk_mb,
    )
    runner = SubprocessRunner(
        terminate_grace_seconds=settings.job_cancel_grace_seconds,
        max_output_bytes=settings.max_subprocess_output_bytes,
    )
    analyzer = MediaAnalyzer(settings, layout, runner)
    component_errors: list[dict[str, str]] = []

    def update_active(**changes: Any) -> None:
        updated = store.update_if_active(job_id, **changes)
        if updated is None:
            raise JobCancelled("Job is no longer active")

    with store.cancel_monitor(job_id) as cancel_check:
        def ensure_not_cancelled() -> None:
            if cancel_check(force=True):
                raise JobCancelled("Job cancellation requested")

        if job.mode == "voice_enhance":
            update_active(
                status="running",
                stage="voice_enhance",
                progress=2.0,
            )
            ensure_not_cancelled()
            enhancer = VoiceEnhancer(settings, layout, runner)

            def enhance_progress(pct: float, stage_name: str) -> None:
                update_active(
                    stage=stage_name,
                    progress=max(2.0, min(99.0, float(pct))),
                )

            enh_result = enhancer.enhance(
                source,
                audio_stream=int(job.options.get("audio_stream", 0)),
                profile=str(job.options.get("profile", "voiceover")),
                backend=str(job.options.get("backend", "ffmpeg_afftdn")),
                custom_params=job.options.get("custom_params"),
                export_wav_path=job.options.get("export_wav_path"),
                overwrite=bool(job.options.get("overwrite", False)),
                force=bool(job.options.get("force", False)),
                cancel_requested=cancel_check,
                progress=enhance_progress,
            )
            ensure_not_cancelled()
            if not fingerprint.still_matches_source():
                raise RuntimeError("Source changed while the job was running")
            result = {
                "cache_key": fingerprint.cache_key,
                "source": str(source),
                "audio_stream": int(job.options.get("audio_stream", 0)),
                "profile": str(enh_result.get("profile", "voiceover")),
                "backend_requested": str(enh_result.get("backend_requested", "")),
                "backend_used": str(enh_result.get("backend_used", "")),
                "loudnorm_mode": str(enh_result.get("loudnorm_mode", "")),
                "output_wav_path": str(enh_result.get("output_wav_path", "")),
                "exported_wav_path": enh_result.get("exported_wav_path"),
                "manifest_path": str(enh_result.get("manifest_path", "")),
                "enhance_status": str(enh_result.get("status", "completed")),
                "warning_count": len(enh_result.get("warnings") or []),
                "errors": [],
            }
            update_active(
                status="completed",
                stage="completed",
                progress=100.0,
                result=result,
                error=None,
            )
            return

        if job.mode == "audio_qa":
            update_active(
                status="running",
                stage="audio_qa",
                progress=2.0,
            )
            ensure_not_cancelled()
            qa_analyzer = AudioQAAnalyzer(settings, layout, runner)

            def qa_progress(pct: float, stage_name: str) -> None:
                update_active(
                    stage=stage_name,
                    progress=max(2.0, min(99.0, float(pct))),
                )

            qa_report = qa_analyzer.analyze(
                source,
                audio_stream=int(job.options.get("audio_stream", 0)),
                target_profile=str(job.options.get("target_profile", "voiceover")),
                window_seconds=float(job.options.get("window_seconds", 1.0)),
                long_pause_seconds=float(job.options.get("long_pause_seconds", 1.5)),
                force=bool(job.options.get("force", False)),
                cancel_requested=cancel_check,
                progress=qa_progress,
            )
            ensure_not_cancelled()
            if not fingerprint.still_matches_source():
                raise RuntimeError("Source changed while the job was running")
            result = {
                "cache_key": fingerprint.cache_key,
                "source": str(source),
                "audio_stream": int(job.options.get("audio_stream", 0)),
                "target_profile": str(qa_report.get("target_profile", "voiceover")),
                "audio_qa_path": str(qa_report.get("artifact_path", "")),
                "qa_status": str(qa_report.get("status", "complete")),
                "defect_count": len(qa_report.get("defects", [])),
                "warning_count": len(qa_report.get("warnings", [])),
                "errors": [],
            }
            update_active(
                status="completed",
                stage="completed",
                progress=100.0,
                result=result,
                error=None,
            )
            return

        update_active(
            status="running",
            stage="metadata",
            progress=1.0,
        )
        ensure_not_cancelled()
        metadata = analyzer.get_video_info(
            source,
            force=bool(job.options.get("force", False)),
            cancel_requested=cancel_check,
        )
        duration = float(metadata["duration_seconds"])
        update_active(stage="metadata_complete", progress=5.0)

        scene_index: dict[str, Any] | None = None
        if job.mode == "index":
            ensure_not_cancelled()

            def scene_progress(completed: int, total: int) -> None:
                ratio = 1.0 if total <= 0 else min(1.0, completed / total)
                update_active(
                    stage="scene_index",
                    progress=5.0 + 20.0 * ratio,
                )

            try:
                update_active(stage="scene_index", progress=5.0)
                scene_index = analyzer.build_scene_index(
                    source,
                    force=bool(job.options.get("force", False)),
                    cancel_requested=cancel_check,
                    progress=scene_progress,
                )
                if scene_index.get("errors"):
                    component_errors.append(
                        {
                            "component": "scene_index",
                            "error": _bounded_component_errors(scene_index["errors"]),
                        }
                    )
            except (MediaCancelledError, JobCancelled):
                raise
            except Exception as error:
                component_errors.append(
                    {"component": "scene_index", "error": _bounded_error(error)}
                )
                LOGGER.exception("Scene indexing failed for job %s", job_id)
            update_active(stage="audio_analysis", progress=25.0)

        audio_activity: dict[str, Any] | None = None
        if job.mode == "index":
            ensure_not_cancelled()
            try:
                audio_activity = analyzer.analyze_audio(
                    source,
                    force=bool(job.options.get("force", False)),
                    cancel_requested=cancel_check,
                )
                if audio_activity.get("errors"):
                    component_errors.append(
                        {
                            "component": "audio_activity",
                            "error": _bounded_component_errors(audio_activity["errors"]),
                        }
                    )
            except (MediaCancelledError, JobCancelled):
                raise
            except Exception as error:
                component_errors.append(
                    {"component": "audio_activity", "error": _bounded_error(error)}
                )
                LOGGER.exception("Audio indexing failed for job %s", job_id)
            update_active(stage="audio_complete", progress=35.0)

        should_transcribe = job.mode == "transcribe" or bool(
            job.options.get("transcribe", True)
        )
        transcript: dict[str, Any] | None = None
        transcript_manifest_path: Path | None = None
        if should_transcribe:
            ensure_not_cancelled()
            start_seconds = (
                float(job.options.get("start_seconds", 0.0))
                if job.mode == "transcribe"
                else 0.0
            )
            requested_end = (
                job.options.get("end_seconds") if job.mode == "transcribe" else None
            )
            end_seconds = duration if requested_end is None else min(
                duration, float(requested_end)
            )
            if end_seconds <= start_seconds:
                raise ValueError("Transcription range is outside the video duration")
            language = str(job.options.get("language", "auto"))

            transcript_cache: Any = layout
            transcript_manifest_path = Path(entry.transcript_manifest_path)
            if job.mode == "transcribe" and (
                start_seconds > 0.0 or end_seconds < duration - 0.001
            ):
                transcript_cache = _range_cache_adapter(
                    entry,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    language=language,
                    backend=settings.resolved_whisper_backend,
                    model=settings.whisper_model,
                    chunk_seconds=settings.transcription_chunk_seconds,
                    overlap_seconds=settings.transcription_overlap_seconds,
                )
                transcript_manifest_path = Path(
                    transcript_cache.transcript_manifest_path
                )

            failed_chunks = 0

            def transcription_progress(payload: dict[str, Any]) -> None:
                nonlocal failed_chunks
                total = max(0, int(payload.get("total_chunks", 0)))
                completed = max(0, int(payload.get("completed_chunks", 0)))
                reported_failed = max(
                    0,
                    int(payload.get("failed_chunks", failed_chunks)),
                )
                reported_processed = max(
                    0,
                    int(
                        payload.get(
                            "processed_chunks",
                            completed + reported_failed,
                        )
                    ),
                )
                if total > 0:
                    completed = min(total, completed)
                    failed_chunks = min(total - completed, reported_failed)
                    processed = min(
                        total,
                        max(reported_processed, completed + failed_chunks),
                    )
                else:
                    completed = 0
                    failed_chunks = 0
                    processed = 0
                ratio = 1.0 if total == 0 else processed / total
                update_active(
                    stage=str(payload.get("stage", "transcription")),
                    progress=35.0 + 64.0 * ratio,
                    chunks_total=total,
                    chunks_done=completed,
                    chunks_failed=failed_chunks,
                )

            update_active(stage="transcription", progress=35.0)
            force_transcription = bool(job.options.get("force", False))
            extra_kwargs: dict[str, Any] = {"force": True} if force_transcription else {}
            try:
                transcript = transcribe_chunks(
                    source,
                    transcript_cache,
                    settings,
                    runner,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    language=language,
                    progress=transcription_progress,
                    cancel_check=cancel_check,
                    **extra_kwargs,
                )
                failed_chunks = int(transcript.get("failed_chunks", failed_chunks))
                update_active(
                    chunks_total=int(transcript.get("total_chunks", 0)),
                    chunks_done=int(transcript.get("completed_chunks", 0)),
                    chunks_failed=failed_chunks,
                )
                if failed_chunks:
                    component_errors.append(
                        {
                            "component": "transcript",
                            "error": f"{failed_chunks} transcription chunk(s) failed",
                        }
                    )
            except TranscriptionCancelled as error:
                raise JobCancelled(str(error)) from error
            except Exception as error:
                component_errors.append(
                    {"component": "transcript", "error": _bounded_error(error)}
                )
                LOGGER.exception("Transcription failed for job %s", job_id)

        ensure_not_cancelled()
        if not fingerprint.still_matches_source():
            raise RuntimeError("Source changed while the job was running")

        result: dict[str, Any] = {
            "cache_key": fingerprint.cache_key,
            "source": str(source),
            "metadata_path": str(entry.metadata_path),
            "scene_index_path": str(entry.scene_index_path) if scene_index else None,
            "audio_activity_path": str(entry.audio_activity_path)
            if audio_activity
            else None,
            "transcript_manifest_path": str(transcript_manifest_path)
            if transcript is not None and transcript_manifest_path is not None
            else None,
            "errors": component_errors,
        }
        final_status = "completed_with_errors" if component_errors else "completed"
        update_active(
            status=final_status,
            stage=final_status,
            progress=100.0,
            result=result,
            error="; ".join(item["error"] for item in component_errors) or None,
        )


def _configure_logging(layout: CacheLayout, job_id: str) -> None:
    # stderr is redirected by JobManager to this job's project-local log.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    LOGGER.info("Worker %s using cache %s", job_id, layout.root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Video MCP background worker")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--job-id", required=True)
    arguments = parser.parse_args(argv)

    settings = Settings.from_env(Path(arguments.project_root))
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=settings.project_root)
    _configure_logging(layout, arguments.job_id)
    try:
        run_job(settings, layout, store, arguments.job_id)
        return 0
    except (
        JobCancelled,
        MediaCancelledError,
        AudioQACancelledError,
        VoiceEnhanceCancelledError,
        DeepFilterNetCancelledError,
        TranscriptionCancelled,
    ) as error:
        LOGGER.info("Job %s cancelled: %s", arguments.job_id, error)
        try:
            store.update_if_active(
                arguments.job_id,
                allow_when_cancelling=True,
                status="cancelled",
                stage="cancelled",
                error=None,
            )
        except Exception:
            LOGGER.exception("Could not persist cancelled state")
        return 2
    except BaseException as error:
        LOGGER.exception("Worker job %s failed", arguments.job_id)
        try:
            store.update_if_active(
                arguments.job_id,
                allow_when_cancelling=False,
                status="failed",
                stage="failed",
                error=_bounded_error(error),
            )
        except Exception:
            LOGGER.exception("Could not persist failed state")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

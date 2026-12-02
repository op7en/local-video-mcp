"""Deterministic subprocess worker used by JobManager integration tests.

The worker intentionally writes nothing to stdout.  Its behavior is controlled
through the job's persisted options so the production manager is exercised
without importing Whisper or invoking FFmpeg.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping


# The worker runs with a synthetic project as cwd.  Add the repository package
# explicitly without relying on PYTHONPATH or the user's environment.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from video_mcp.cache import CacheLayout  # noqa: E402
from video_mcp.config import Settings  # noqa: E402
from video_mcp.store import JobStore  # noqa: E402


def _number_option(
    options: Mapping[str, Any],
    name: str,
    default: float,
) -> float:
    value = options.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _model_directive(options: Mapping[str, Any], prefix: str) -> str | None:
    model = str(options.get("whisper_model", ""))
    marker = f"{prefix}:"
    return model[len(marker) :] if model.startswith(marker) else None


def _delay_seconds(options: Mapping[str, Any]) -> float:
    directive = _model_directive(options, "fake-delay")
    raw: Any = directive if directive is not None else options.get(
        "fake_delay_seconds",
        0.8,
    )
    try:
        return max(0.05, min(float(raw), 30.0))
    except (TypeError, ValueError):
        return 0.8


def _exit_code(options: Mapping[str, Any]) -> int:
    directive = _model_directive(options, "fake-exit")
    raw: Any = directive if directive is not None else options.get("fake_exit_code", 0)
    try:
        return max(0, min(int(raw), 125))
    except (TypeError, ValueError):
        return 2


def _write_required_artifacts(
    layout: CacheLayout,
    cache_key: str,
    source: str,
    mode: str,
    options: Mapping[str, Any],
) -> dict[str, str]:
    entry = layout.entry(cache_key)
    layout.write_json(
        entry.metadata_path,
        {
            "fingerprint": cache_key,
            "path": source,
            "duration_seconds": 8.0,
        },
    )
    artifacts: dict[str, str] = {"metadata": str(entry.metadata_path)}
    if mode == "index":
        for name, path, payload in (
            (
                "scene_index",
                entry.scene_index_path,
                {
                    "fingerprint": cache_key,
                    "path": source,
                    "scene_detection_enabled": bool(
                        options.get("scene_detection_enabled", True)
                    ),
                    "scene_threshold": float(options.get("scene_threshold", 0.35)),
                    "sample_count_requested": max(
                        2, min(int(options.get("scene_sample_count", 48)), 240)
                    ),
                    "thumbnail_width": min(
                        int(options.get("thumbnail_width", 480)), 320
                    ),
                    "representative_timestamps": [1.0],
                    "errors": [],
                },
            ),
            (
                "audio_activity",
                entry.audio_activity_path,
                {
                    "fingerprint": cache_key,
                    "path": source,
                    "status": "complete",
                    "has_audio": True,
                    "silence_threshold_db": float(
                        options.get("audio_silence_threshold_db", -35.0)
                    ),
                    "silence_minimum_seconds": float(
                        options.get("audio_silence_min_seconds", 0.6)
                    ),
                    "activity_window_seconds": float(
                        options.get("audio_activity_window_seconds", 5.0)
                    ),
                    "speech_intervals": [],
                    "errors": [],
                },
            ),
        ):
            layout.write_json(path, payload)
            artifacts[name] = str(path)
        if bool(options.get("transcribe", True)):
            layout.write_json(
                entry.transcript_manifest_path,
                _transcript_manifest(cache_key, source, options),
            )
            artifacts["transcript"] = str(entry.transcript_manifest_path)
    else:
        layout.write_json(
            entry.transcript_manifest_path,
            _transcript_manifest(cache_key, source, options),
        )
        artifacts["transcript"] = str(entry.transcript_manifest_path)
    return artifacts


def _transcript_manifest(
    cache_key: str,
    source: str,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "fingerprint": cache_key,
        "source": source,
        "status": "completed",
        "backend": str(options.get("whisper_backend", "openai-whisper")),
        "model": str(options.get("whisper_model", "base")),
        "language_requested": str(options.get("language", "auto")),
        "chunk_seconds": float(options.get("transcription_chunk_seconds", 180.0)),
        "overlap_seconds": float(
            options.get("transcription_overlap_seconds", 5.0)
        ),
        "start_seconds": float(options.get("start_seconds", 0.0)),
        "end_seconds": min(8.0, float(options.get("end_seconds") or 8.0)),
        "total_chunks": 1,
        "completed_chunks": 1,
        "processed_chunks": 1,
        "failed_chunks": 0,
        "chunks": [{"index": 0, "status": "completed"}],
        "errors": [],
        "segments": [],
    }


def run(project_root: Path, job_id: str) -> int:
    settings = Settings.from_env(project_root=project_root, env={})
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project_root)
    job = store.get(job_id)
    if job is None:
        return 3

    options = job.options
    delay = _delay_seconds(options)
    exit_code = _exit_code(options)
    steps = max(2, min(int(_number_option(options, "fake_steps", 5)), 20))
    store.update(
        job_id,
        status="running",
        stage="fake_worker",
        progress=max(job.progress, 1.0),
        pid=os.getpid(),
        chunks_total=steps,
    )

    for step in range(1, steps + 1):
        if store.is_cancel_requested(job_id):
            store.update(
                job_id,
                status="cancelled",
                stage="cancelled",
                pid=None,
            )
            return 0
        time.sleep(delay / steps)
        store.update(
            job_id,
            stage="fake_progress",
            progress=min(95.0, step * 90.0 / steps),
            chunks_done=step,
        )
        if exit_code and step >= max(1, steps // 2):
            return exit_code

    artifacts = _write_required_artifacts(
        layout,
        job.cache_key,
        job.source,
        job.mode,
        options,
    )
    store.update(
        job_id,
        status="completed",
        stage="completed",
        progress=100.0,
        pid=None,
        result={
            "artifacts": artifacts,
            "fake_worker": True,
            "cache_key": job.cache_key,
            "source": job.source,
            "metadata_path": artifacts.get("metadata"),
            "scene_index_path": artifacts.get("scene_index"),
            "audio_activity_path": artifacts.get("audio_activity"),
            "transcript_manifest_path": artifacts.get("transcript"),
            "errors": [],
        },
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    arguments = parser.parse_args()
    return run(arguments.project_root.resolve(strict=True), arguments.job_id)


if __name__ == "__main__":
    raise SystemExit(main())

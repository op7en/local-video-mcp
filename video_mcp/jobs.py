"""Background worker lifecycle for long-running local video analysis."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import psutil

from .audio_qa import (
    _is_valid_cached_audio_qa,
    audio_qa_cache_path,
    normalize_target_profile,
)
from .cache import CacheEntryPaths, CacheLayout, SourceFingerprint, read_json
from .config import ALLOWED_SETTINGS_ENV_NAMES, Settings
from .resources import check_resource_preflight, detect_power_state
from .security import sanitize_subprocess_env, validate_job_id, validate_language
from .store import ACTIVE_STATUSES, TERMINAL_STATUSES, JobRecord, JobStore
from .subprocesses import terminate_process_tree
from .voice_enhance import (
    _is_valid_cached_enhancement,
    enhancement_manifest_path,
    normalize_enhance_backend,
    normalize_enhance_profile,
    resolve_enhancement_params,
    validate_export_wav_path,
)


LOGGER = logging.getLogger(__name__)


WorkerCommandFactory = Callable[[str], Sequence[str | os.PathLike[str]]]

_INSTANCE_LEASE_SECONDS = 30.0
_RECOVERY_BATCH_SIZE = 1000


def _process_creation_flags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) | int(
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )


def _bounded_error(error: BaseException, limit: int = 2000) -> str:
    message = " ".join(str(error).split()) or type(error).__name__
    return message if len(message) <= limit else message[: limit - 1] + "…"


def _json_mapping(path: Path) -> dict[str, Any] | None:
    """Read one cache artifact only when it is a valid JSON object."""

    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None
    return dict(payload) if isinstance(payload, dict) else None


def _float_equal(value: Any, expected: Any) -> bool:
    try:
        left = float(value)
        right = float(expected)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(left) and math.isfinite(right) and math.isclose(
        left, right, rel_tol=0.0, abs_tol=1e-6
    )


def _same_source(value: Any, source: Path) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        return Path(value).resolve(strict=False) == source
    except (OSError, RuntimeError, ValueError):
        return False


def _base_artifact_valid(
    payload: Mapping[str, Any] | None,
    fingerprint: SourceFingerprint,
    *,
    source_field: str,
) -> bool:
    return bool(
        payload is not None
        and str(payload.get("fingerprint", "")) == fingerprint.cache_key
        and _same_source(payload.get(source_field), fingerprint.path)
    )


def _metadata_duration(
    path: Path,
    fingerprint: SourceFingerprint,
) -> float | None:
    payload = _json_mapping(path)
    if not _base_artifact_valid(payload, fingerprint, source_field="path"):
        return None
    assert payload is not None
    try:
        duration = float(payload["duration_seconds"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def _metadata_valid(path: Path, fingerprint: SourceFingerprint) -> bool:
    return _metadata_duration(path, fingerprint) is not None


def _scene_valid(
    path: Path,
    fingerprint: SourceFingerprint,
    options: Mapping[str, Any],
) -> bool:
    payload = _json_mapping(path)
    if not _base_artifact_valid(payload, fingerprint, source_field="path"):
        return False
    assert payload is not None
    try:
        requested = max(2, min(int(options["scene_sample_count"]), 240))
        width = min(int(options["thumbnail_width"]), 320)
        cached_requested = int(payload.get("sample_count_requested", -1))
        cached_width = int(payload.get("thumbnail_width", -1))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    errors = payload.get("errors", [])
    return (
        isinstance(errors, list)
        and not errors
        and payload.get("scene_detection_enabled")
        is bool(options.get("scene_detection_enabled"))
        and cached_requested == requested
        and cached_width == width
        and _float_equal(payload.get("scene_threshold"), options.get("scene_threshold"))
    )


def _audio_valid(
    path: Path,
    fingerprint: SourceFingerprint,
    options: Mapping[str, Any],
) -> bool:
    payload = _json_mapping(path)
    if not _base_artifact_valid(payload, fingerprint, source_field="path"):
        return False
    assert payload is not None
    errors = payload.get("errors", [])
    if not isinstance(errors, list) or errors:
        return False
    if payload.get("has_audio") is False:
        return payload.get("status") == "no_audio"
    return (
        payload.get("status") == "complete"
        and _float_equal(
            payload.get("silence_threshold_db"),
            options.get("audio_silence_threshold_db"),
        )
        and _float_equal(
            payload.get("silence_minimum_seconds"),
            max(0.05, float(options.get("audio_silence_min_seconds", 0.6))),
        )
        and _float_equal(
            payload.get("activity_window_seconds"),
            max(0.25, float(options.get("audio_activity_window_seconds", 5.0))),
        )
    )


def _transcript_valid(
    path: Path,
    fingerprint: SourceFingerprint,
    options: Mapping[str, Any],
    *,
    mode: str,
    source_duration: float | None = None,
) -> bool:
    payload = _json_mapping(path)
    if not _base_artifact_valid(payload, fingerprint, source_field="source"):
        return False
    assert payload is not None
    try:
        total = int(payload["total_chunks"])
        completed = int(payload["completed_chunks"])
        processed = int(payload["processed_chunks"])
        failed = int(payload["failed_chunks"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    backend = str(payload.get("backend", "")).casefold().replace("_", "-")
    expected_backend = str(options.get("whisper_backend", "")).casefold().replace(
        "_", "-"
    )
    backend_matches = (
        backend in {"openai-whisper", "faster-whisper"}
        if expected_backend == "auto"
        else backend == expected_backend
    )
    if not (
        payload.get("status") == "completed"
        and total >= 0
        and completed == total
        and processed == total
        and failed == 0
        and isinstance(payload.get("errors", []), list)
        and not payload.get("errors", [])
        and isinstance(payload.get("chunks"), list)
        and len(payload.get("chunks", [])) == total
        and isinstance(payload.get("segments"), list)
        and backend_matches
        and str(payload.get("model", "")) == str(options.get("whisper_model", ""))
        and str(payload.get("language_requested", "")).casefold()
        == str(options.get("language", "")).casefold()
        and _float_equal(
            payload.get("chunk_seconds"), options.get("transcription_chunk_seconds")
        )
        and _float_equal(
            payload.get("overlap_seconds"),
            options.get("transcription_overlap_seconds"),
        )
    ):
        return False
    expected_start = float(options.get("start_seconds", 0.0)) if mode == "transcribe" else 0.0
    if not _float_equal(payload.get("start_seconds"), expected_start):
        return False
    expected_end = options.get("end_seconds") if mode == "transcribe" else None
    if expected_end is None:
        return True
    effective_end = float(expected_end)
    if source_duration is not None:
        effective_end = min(effective_end, source_duration)
    return _float_equal(payload.get("end_seconds"), effective_end)


def _transcription_semantic_options(settings: Settings) -> dict[str, Any]:
    """Settings whose values change transcript artifacts or chunk topology."""

    return {
        "whisper_backend": str(settings.whisper_backend),
        "whisper_model": str(settings.whisper_model),
        "transcription_chunk_seconds": float(
            settings.transcription_chunk_seconds
        ),
        "transcription_overlap_seconds": float(
            settings.transcription_overlap_seconds
        ),
    }


def _index_semantic_options(settings: Settings) -> dict[str, Any]:
    """Settings whose values change scene or audio index artifacts."""

    return {
        "scene_sample_count": int(settings.scene_sample_count),
        "scene_detection_enabled": bool(settings.scene_detection_enabled),
        "scene_threshold": float(settings.scene_threshold),
        "thumbnail_width": int(settings.thumbnail_width),
        "audio_silence_threshold_db": float(
            settings.audio_silence_threshold_db
        ),
        "audio_silence_min_seconds": float(
            settings.audio_silence_min_seconds
        ),
        "audio_activity_window_seconds": float(
            settings.audio_activity_window_seconds
        ),
    }


def _worker_pid_matches(pid: int, job_id: str) -> bool:
    """Verify a persisted PID before ever terminating it after a restart."""

    try:
        process = psutil.Process(pid)
        command = " ".join(process.cmdline())
    except (psutil.Error, OSError):
        return False
    return job_id in command and (
        "video_mcp.worker" in command or "fake_worker" in command
    )


def _terminate_verified_pid(pid: int, job_id: str, grace_seconds: float) -> bool:
    if not _worker_pid_matches(pid, job_id):
        return False
    try:
        parent = psutil.Process(pid)
        targets = [*reversed(parent.children(recursive=True)), parent]
        for process in targets:
            try:
                process.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(targets, timeout=max(0.1, grace_seconds))
        for process in alive:
            try:
                process.kill()
            except psutil.Error:
                pass
        _, still_alive = psutil.wait_procs(alive, timeout=max(0.1, grace_seconds))
        return not still_alive
    except (psutil.Error, OSError):
        return False


class JobManager:
    """Queue and supervise isolated worker processes.

    The MCP request only inserts a SQLite row.  A daemon scheduler starts at
    most ``max_index_workers`` workers and records any abnormal process exit.
    """

    def __init__(
        self,
        settings: Settings,
        layout: CacheLayout | None = None,
        store: JobStore | None = None,
        *,
        worker_command_factory: WorkerCommandFactory | None = None,
        scheduler_interval_seconds: float = 0.2,
        recover_active_jobs: bool = True,
    ) -> None:
        self.settings = settings
        self.layout = layout or CacheLayout.from_settings(settings)
        self.store = store or JobStore(
            self.layout.database_path,
            project_root=settings.project_root,
        )
        self._worker_command_factory = (
            worker_command_factory or self._default_worker_command
        )
        self._scheduler_interval = max(0.05, scheduler_interval_seconds)
        self._instance_id = str(uuid.uuid4())
        self._lease_seconds = max(
            _INSTANCE_LEASE_SECONDS,
            self._scheduler_interval * 20.0,
            float(settings.job_cancel_grace_seconds) * 3.0,
        )
        self._lock = threading.RLock()
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._adopted_processes: dict[str, int] = {}
        self._stop = threading.Event()
        self._wake = threading.Event()

        if recover_active_jobs:
            self._recover_active_jobs()
            self._run_safe_cache_maintenance()
        self._scheduler = threading.Thread(
            target=self._scheduler_loop,
            name="video-mcp-job-scheduler",
            daemon=True,
        )
        self._scheduler.start()

    def _default_worker_command(self, job_id: str) -> Sequence[str]:
        return [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "video_mcp.worker",
            "--project-root",
            str(self.settings.project_root),
            "--job-id",
            job_id,
        ]

    def _recover_active_jobs(self) -> None:
        """Adopt live expired workers and reconcile only dead expired leases."""

        for job in self.store.list_recoverable_active(limit=_RECOVERY_BATCH_SIZE):
            if job.pid is not None and _worker_pid_matches(job.pid, job.job_id):
                adopted = self.store.adopt_expired_active(
                    job.job_id,
                    self._instance_id,
                    lease_seconds=self._lease_seconds,
                )
                if adopted is not None:
                    self._adopted_processes[job.job_id] = job.pid
                continue
            self.store.reconcile_expired_job(
                job.job_id,
                reason="The owning MCP instance lease expired and its worker is not alive",
            )

    def _run_safe_cache_maintenance(self) -> None:
        """Clean stale temp files and disposable caches without touching active jobs."""

        try:
            active = self.store.list_active(limit=1000)
            active_keys = {job.cache_key for job in active}
            active_ids = {job.job_id for job in active}
            self.layout.cleanup_orphaned_temp(
                active_cache_keys=active_keys,
                active_job_ids=active_ids,
            )
            if self.settings.max_cache_size_mb > 0:
                self.layout.enforce_disposable_quota(
                    self.settings.max_cache_size_mb,
                    active_cache_keys=active_keys,
                )
        except Exception:
            LOGGER.warning("Safe cache maintenance skipped due to error", exc_info=True)

    def _cache_hit(
        self,
        fingerprint: SourceFingerprint,
        entry: CacheEntryPaths,
        mode: str,
        options: Mapping[str, Any],
    ) -> JobRecord | None:
        previous = self.store.find_latest_completed(
            fingerprint.cache_key,
            mode,
            options,
        )
        if previous is None:
            return None
        if mode == "voice_enhance":
            if options.get("export_wav_path"):
                return None
            audio_stream = int(options.get("audio_stream", 0))
            profile = str(options.get("profile", "voiceover"))
            backend = str(options.get("backend", "ffmpeg_afftdn"))
            params = options.get("parameters") or {}
            manifest_path = enhancement_manifest_path(
                entry, audio_stream=audio_stream, profile=profile
            )
            payload = _json_mapping(manifest_path)
            if not _is_valid_cached_enhancement(
                payload,
                fingerprint,
                audio_stream=audio_stream,
                profile=profile,
                backend=backend,
                params=params,
            ):
                return None
            return previous
        if mode == "audio_qa":
            audio_stream = int(options.get("audio_stream", 0))
            qa_path = audio_qa_cache_path(entry, audio_stream)
            payload = _json_mapping(qa_path)
            if not _is_valid_cached_audio_qa(
                payload,
                fingerprint,
                audio_stream=audio_stream,
                target_profile=str(options.get("target_profile", "voiceover")),
                window_seconds=float(options.get("window_seconds", 1.0)),
                silence_threshold_db=float(
                    options.get(
                        "audio_silence_threshold_db",
                        self.settings.audio_silence_threshold_db,
                    )
                ),
            ):
                return None
            return previous
        if mode == "index":
            if not (
                _metadata_valid(entry.metadata_path, fingerprint)
                and _scene_valid(entry.scene_index_path, fingerprint, options)
                and _audio_valid(entry.audio_activity_path, fingerprint, options)
            ):
                return None
            if bool(options.get("transcribe", True)):
                if not _transcript_valid(
                    entry.transcript_manifest_path,
                    fingerprint,
                    options,
                    mode=mode,
                ):
                    return None
        else:
            source_duration = _metadata_duration(entry.metadata_path, fingerprint)
            if source_duration is None:
                return None
            manifest_value = (
                previous.result.get("transcript_manifest_path")
                if isinstance(previous.result, dict)
                else None
            )
            manifest_path = (
                Path(manifest_value).resolve(strict=False)
                if manifest_value
                else entry.transcript_manifest_path
            )
            if not manifest_path.is_relative_to(self.layout.root):
                return None
            if not _transcript_valid(
                manifest_path,
                fingerprint,
                options,
                mode=mode,
                source_duration=source_duration,
            ):
                return None
        return previous

    def start_index(
        self,
        path: str | Path,
        *,
        language: str = "auto",
        transcribe: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        normalized_language = validate_language(language)
        return self._start(
            path,
            mode="index",
            options={
                "language": normalized_language,
                "transcribe": bool(transcribe),
                **_transcription_semantic_options(self.settings),
                **_index_semantic_options(self.settings),
            },
            force=force,
        )

    def start_transcription(
        self,
        path: str | Path,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
        language: str = "auto",
        force: bool = False,
    ) -> dict[str, Any]:
        normalized_language = validate_language(language)
        start = float(start_seconds)
        end = None if end_seconds is None else float(end_seconds)
        if not math.isfinite(start) or start < 0:
            raise ValueError("start_seconds must be a finite number >= 0")
        if end is not None and (not math.isfinite(end) or end <= start):
            raise ValueError(
                "end_seconds must be finite and greater than start_seconds"
            )
        return self._start(
            path,
            mode="transcribe",
            options={
                "start_seconds": start,
                "end_seconds": end,
                "language": normalized_language,
                **_transcription_semantic_options(self.settings),
            },
            force=force,
        )

    def start_audio_qa(
        self,
        path: str | Path,
        *,
        audio_stream: int = 0,
        target_profile: str = "voiceover",
        window_seconds: float = 1.0,
        long_pause_seconds: float = 1.5,
        force: bool = False,
    ) -> dict[str, Any]:
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        profile = normalize_target_profile(target_profile)
        win_sec = float(window_seconds)
        pause_sec = float(long_pause_seconds)
        if not math.isfinite(win_sec) or win_sec < 0.25 or win_sec > 10.0:
            raise ValueError("window_seconds must be finite and between 0.25 and 10.0")
        if not math.isfinite(pause_sec) or pause_sec < 0.3 or pause_sec > 30.0:
            raise ValueError("long_pause_seconds must be finite and between 0.3 and 30.0")
        return self._start(
            path,
            mode="audio_qa",
            options={
                "audio_stream": stream_idx,
                "target_profile": profile,
                "window_seconds": win_sec,
                "long_pause_seconds": pause_sec,
                "audio_silence_threshold_db": float(
                    self.settings.audio_silence_threshold_db
                ),
                "audio_silence_min_seconds": float(
                    self.settings.audio_silence_min_seconds
                ),
            },
            force=force,
        )

    def start_voice_enhance(
        self,
        path: str | Path,
        *,
        audio_stream: int = 0,
        profile: str = "voiceover",
        backend: str = "ffmpeg_afftdn",
        custom_params: Mapping[str, Any] | None = None,
        export_wav_path: str | Path | None = None,
        overwrite: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        prof = normalize_enhance_profile(profile)
        backend_req = normalize_enhance_backend(backend)
        params = resolve_enhancement_params(prof, custom_params)
        fingerprint, _ = self.layout.for_source(path)
        export_str: str | None = None
        if export_wav_path is not None and str(export_wav_path).strip():
            validated = validate_export_wav_path(
                export_wav_path,
                source_path=fingerprint.path,
                allowed_roots=self.settings.allowed_source_roots,
                require_allowed_roots=self.settings.require_allowed_roots,
                overwrite=bool(overwrite),
            )
            export_str = str(validated)
        return self._start(
            path,
            mode="voice_enhance",
            options={
                "audio_stream": stream_idx,
                "profile": prof,
                "backend": backend_req,
                "parameters": params,
                "custom_params": dict(custom_params) if custom_params else None,
                "export_wav_path": export_str,
                "overwrite": bool(overwrite),
            },
            force=force,
        )

    def _start(
        self,
        path: str | Path,
        *,
        mode: str,
        options: Mapping[str, Any],
        force: bool,
    ) -> dict[str, Any]:
        if mode not in {"index", "transcribe", "audio_qa", "voice_enhance"}:
            raise ValueError(f"Unsupported job mode: {mode}")
        fingerprint, entry = self.layout.for_source(path)
        self.layout.write_json(entry.fingerprint_path, fingerprint.to_dict())
        persisted_options = dict(options)
        persisted_options["force"] = bool(force)

        with self._lock:
            active = self.store.find_active(
                fingerprint.cache_key,
                mode,
                persisted_options,
            )
            if active is not None:
                payload = active.to_dict()
                payload["reused_active_job"] = True
                return payload

            if not force:
                previous = self._cache_hit(
                    fingerprint, entry, mode, persisted_options
                )
                if previous is not None:
                    cached = self.store.create(
                        fingerprint.cache_key,
                        fingerprint.path,
                        mode=mode,
                        options=persisted_options,
                        status="completed",
                        stage="cache_hit",
                        cached=True,
                        progress=100.0,
                    )
                    reused_result = (
                        dict(previous.result)
                        if isinstance(previous.result, dict)
                        else {"artifacts": previous.result}
                    )
                    reused_result["cache_key"] = fingerprint.cache_key
                    reused_result["reused_job_id"] = previous.job_id
                    cached = self.store.update(
                        cached.job_id,
                        result=reused_result,
                    )
                    payload = cached.to_dict()
                    payload["cache_hit"] = True
                    return payload

            job, reused = self.store.create_or_get_active(
                fingerprint.cache_key,
                fingerprint.path,
                mode=mode,
                options=persisted_options,
                owner_id=self._instance_id,
                lease_seconds=self._lease_seconds,
            )
            if reused:
                payload = job.to_dict()
                payload["reused_active_job"] = True
                return payload
            self._wake.set()
            return job.to_dict()

    def get_status(self, job_id: str) -> dict[str, Any]:
        safe_job_id = validate_job_id(job_id)
        self._reap_finished()
        job = self.store.get(safe_job_id)
        if job is None:
            return {"error": "Job not found", "job_id": safe_job_id}
        payload = job.to_dict()
        if job.status in ACTIVE_STATUSES and job.pid is not None:
            try:
                payload["worker_alive"] = _worker_pid_matches(job.pid, job.job_id)
            except (psutil.Error, OSError):
                payload["worker_alive"] = None
        return payload

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        self._reap_finished()
        bounded = max(1, min(int(limit), 100))
        return [job.to_dict() for job in self.store.list_jobs(limit=bounded)]

    def cancel(self, job_id: str) -> dict[str, Any]:
        safe_job_id = validate_job_id(job_id)
        with self._lock:
            job = self.store.get(safe_job_id)
            if job is None:
                return {"error": "Job not found", "job_id": safe_job_id}
            if job.status in TERMINAL_STATUSES:
                payload = job.to_dict()
                payload["cancelled_now"] = False
                return payload

            self.store.request_cancel(safe_job_id)
            process = self._processes.pop(safe_job_id, None)
            adopted_pid = self._adopted_processes.pop(safe_job_id, None)
            target_pid = job.pid if job.pid is not None else adopted_pid

        # Wait for process-tree termination outside self._lock so concurrent
        # start_index/start_transcription and scheduler ticks are never blocked.
        stopped = True
        if process is not None:
            stopped = terminate_process_tree(
                process,
                grace_seconds=self.settings.job_cancel_grace_seconds,
            )
        elif target_pid is not None and _worker_pid_matches(target_pid, safe_job_id):
            stopped = _terminate_verified_pid(
                target_pid,
                safe_job_id,
                self.settings.job_cancel_grace_seconds,
            )

        if stopped:
            cancelled = self.store.update_if_active(
                safe_job_id,
                allow_when_cancelling=True,
                status="cancelled",
                stage="cancelled",
                cancel_requested=True,
                pid=None,
            )
            current = cancelled or self.store.get(safe_job_id)
            assert current is not None
            payload = current.to_dict()
            payload["cancelled_now"] = current.status == "cancelled"
            self._wake.set()
            return payload

        with self._lock:
            if process is not None and process.poll() is None:
                self._processes[safe_job_id] = process
            elif target_pid is not None:
                self._adopted_processes[safe_job_id] = target_pid
        current = self.store.get(safe_job_id)
        assert current is not None
        payload = current.to_dict()
        payload["cancelled_now"] = False
        payload["worker_stopped"] = False
        self._wake.set()
        return payload

    def _scheduler_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.store.renew_owner_leases(
                    self._instance_id,
                    lease_seconds=self._lease_seconds,
                )
                self._recover_active_jobs()
                self._reap_finished()
                self._reap_adopted()
                self._start_queued_jobs()
            except Exception:
                LOGGER.exception("Background job scheduler iteration failed")
            self._wake.wait(self._scheduler_interval)
            self._wake.clear()

    def _start_queued_jobs(self) -> None:
        with self._lock:
            running = sum(
                1 for process in self._processes.values() if process.poll() is None
            )
            running += sum(
                1
                for job_id, pid in self._adopted_processes.items()
                if _worker_pid_matches(pid, job_id)
            )
            power = detect_power_state(self.settings)
            capacity = power.max_heavy_workers - running
            if capacity <= 0:
                return
            queued = self.store.list_queued_for_owner(
                self._instance_id,
                limit=capacity,
            )
            for job in queued:
                if self.store.is_cancel_requested(job.job_id):
                    self.store.update(
                        job.job_id,
                        status="cancelled",
                        stage="cancelled",
                    )
                    continue
                self._spawn(job)

    def _spawn(self, job: JobRecord) -> None:
        claimed = self.store.claim_queued(
            job.job_id,
            self._instance_id,
            lease_seconds=self._lease_seconds,
        )
        if claimed is None:
            return
        try:
            check_resource_preflight(
                self.layout.root,
                min_free_ram_mb=self.settings.min_free_ram_mb,
                min_free_disk_mb=self.settings.min_free_disk_mb,
            )
            argv = [
                os.fspath(part) for part in self._worker_command_factory(job.job_id)
            ]
            if not argv:
                raise ValueError("worker command must not be empty")
            log_path = self.layout.job_log_path(job.job_id)
            worker_env = sanitize_subprocess_env(
                extra_allow_keys=ALLOWED_SETTINGS_ENV_NAMES,
                temp_dir=self.layout.temp_dir,
            )
            package_root = str(Path(__file__).resolve().parents[1])
            existing_pythonpath = worker_env.get("PYTHONPATH", "")
            worker_env["PYTHONPATH"] = (
                f"{package_root}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else package_root
            )
            with log_path.open("ab") as log_stream:
                kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": log_stream,
                    "cwd": self.settings.project_root,
                    "env": worker_env,
                    "shell": False,
                }
                if os.name == "nt":
                    kwargs["creationflags"] = _process_creation_flags()
                else:
                    kwargs["start_new_session"] = True
                process = subprocess.Popen(argv, **kwargs)
        except Exception as error:
            self.store.fail_owned_active(
                job.job_id,
                self._instance_id,
                stage="worker_spawn",
                error=f"Worker could not be started: {_bounded_error(error)}",
            )
            LOGGER.exception("Could not start worker for job %s", job.job_id)
            return
        self._processes[job.job_id] = process
        # Do not resurrect a terminal row when a very fast child finishes before
        # the parent reaches this point.
        self.store.set_worker_pid(
            job.job_id,
            self._instance_id,
            process.pid,
            lease_seconds=self._lease_seconds,
        )

    def _reap_finished(self) -> None:
        with self._lock:
            for job_id, process in list(self._processes.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                self._processes.pop(job_id, None)
                job = self.store.get(job_id)
                if job is None or job.status in TERMINAL_STATUSES:
                    continue
                if job.cancel_requested:
                    self.store.update_if_active(
                        job_id,
                        allow_when_cancelling=True,
                        status="cancelled",
                        stage="cancelled",
                        pid=None,
                    )
                else:
                    self.store.fail_owned_active(
                        job_id,
                        self._instance_id,
                        stage="worker_exit",
                        error=f"Worker exited unexpectedly with code {returncode}",
                    )

    def _reap_adopted(self) -> None:
        """Monitor orphan workers adopted after an expired manager lease."""

        with self._lock:
            for job_id, pid in list(self._adopted_processes.items()):
                job = self.store.get(job_id)
                if job is None or job.status in TERMINAL_STATUSES:
                    self._adopted_processes.pop(job_id, None)
                    continue
                if _worker_pid_matches(pid, job_id):
                    continue
                self._adopted_processes.pop(job_id, None)
                if job.cancel_requested:
                    self.store.update_if_active(
                        job_id,
                        allow_when_cancelling=True,
                        status="cancelled",
                        stage="cancelled",
                        pid=None,
                    )
                else:
                    self.store.fail_owned_active(
                        job_id,
                        self._instance_id,
                        stage="worker_exit",
                        error="Adopted worker exited without publishing terminal state",
                    )

    def shutdown(self, *, cancel_running: bool = True) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._wake.set()
        if cancel_running:
            for job in self.store.list_active(owner_id=self._instance_id):
                try:
                    self.cancel(job.job_id)
                except Exception:
                    LOGGER.exception("Could not cancel job %s during shutdown", job.job_id)
        self._scheduler.join(timeout=5.0)

    def __enter__(self) -> JobManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

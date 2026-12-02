"""MCP-facing API for cache-backed local video analysis.

Heavy indexing and transcription are delegated to :mod:`video_mcp.worker`.
The stdio process only performs bounded operations and reads persisted results.
"""

from __future__ import annotations

from bisect import bisect_right
from difflib import SequenceMatcher
import importlib.util
import json
from logging.handlers import RotatingFileHandler
import logging
import math
import os
import stat
from pathlib import Path
import re
import shutil
import sys
import threading
from typing import Any

from mcp.server.mcpserver import Image, MCPServer

from .audio_compare import AudioVersionComparator
from .audio_qa import (
    SCHEMA_VERSION as AUDIO_QA_SCHEMA_VERSION,
    AudioQAAnalyzer,
    audio_qa_cache_path,
    normalize_target_profile,
)
from .cache import CacheLayout, SourceFingerprint, read_json
from .config import Settings
from .deepfilter import DeepFilterNet3Adapter
from .jobs import JobManager
from .media import MediaAnalyzer
from .resources import detect_power_state
from .security import (
    inspect_local_component,
    reject_link_components,
    validate_job_id,
    validate_language,
    validate_source_path,
)
from .store import JobStore
from .voice_enhance import (
    SCHEMA_VERSION as VOICE_ENHANCE_SCHEMA_VERSION,
    VoiceEnhancer,
    enhancement_manifest_path,
    normalize_enhance_profile,
)


LOGGER = logging.getLogger(__name__)
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mts", ".m2ts"}
)
IGNORED_DIRECTORY_NAMES = frozenset(
    {
        ".analysis-cache",
        ".analysis-work",
        ".git",
        ".mcp-cache",
        ".tmp",
        ".venv",
        "__pycache__",
        "remotion-edit",
    }
)
DEFAULT_TRANSCRIPT_WINDOW_SECONDS = 300.0
MAX_TRANSCRIPT_WINDOW_SECONDS = 1800.0
MAX_TRANSCRIPT_SEGMENTS = 250
MAX_TRANSCRIPT_CHARACTERS = 50_000
MAX_SEARCH_QUERY_CHARACTERS = 1000
MAX_SEARCH_QUERY_RAW_CHARACTERS = 4096
MAX_SEARCH_SNIPPET_CHARACTERS = 2000
MAX_TRANSCRIPT_MANIFESTS = 256
MAX_TRANSCRIPT_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_TRANSCRIPT_MANIFEST_TOTAL_BYTES = 32 * 1024 * 1024
MAX_TRANSCRIPT_SEGMENTS_SCANNED = 100_000
MAX_TRANSCRIPT_CANDIDATES = 5_000


class Runtime:
    """Process-local services shared by MCP tool calls."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.settings = Settings.from_env(project_root)
        self.layout = CacheLayout.from_settings(self.settings)
        self.store = JobStore(
            self.layout.database_path,
            project_root=self.settings.project_root,
        )
        self.media = MediaAnalyzer(self.settings, self.layout)
        self.audio_qa = AudioQAAnalyzer(self.settings, self.layout)
        self.voice_enhancer = VoiceEnhancer(self.settings, self.layout)
        self.audio_comparator = AudioVersionComparator(self.settings, self.layout)
        self.deepfilter = DeepFilterNet3Adapter(self.settings)
        self.jobs = JobManager(self.settings, self.layout, self.store)
        self._closed = False

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.jobs.shutdown(cancel_running=True)


_runtime: Runtime | None = None
_runtime_lock = threading.Lock()


def get_runtime() -> Runtime:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = Runtime()
        return _runtime


def shutdown_runtime() -> None:
    global _runtime
    with _runtime_lock:
        current = _runtime
        _runtime = None
    if current is not None:
        current.shutdown()


def _configure_logging() -> None:
    settings = Settings.from_env()
    layout = CacheLayout.from_settings(settings)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if not any(getattr(handler, "_video_mcp_stderr", False) for handler in root.handlers):
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler._video_mcp_stderr = True  # type: ignore[attr-defined]
        stderr_handler.setFormatter(formatter)
        root.addHandler(stderr_handler)

    log_path = layout.logs_dir / "server.log"
    if not any(
        getattr(handler, "baseFilename", None) == str(log_path)
        for handler in root.handlers
    ):
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def _bounded_error(error: BaseException, limit: int = 2000) -> str:
    message = re.sub(r"\s+", " ", str(error)).strip()
    if not message:
        message = type(error).__name__
    return message if len(message) <= limit else message[: limit - 1] + "…"


def _error(error: BaseException) -> dict[str, Any]:
    LOGGER.warning("Tool operation failed: %s", _bounded_error(error))
    payload: dict[str, Any] = {
        "error": _bounded_error(error),
        "error_type": type(error).__name__,
    }
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        payload["details"] = details
    return payload


def _finite(value: float, name: str, *, minimum: float | None = None) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return number


def _source_entry(path: str) -> tuple[SourceFingerprint, Any]:
    return get_runtime().layout.for_source(path)


def _read_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise RuntimeError(f"Cached JSON is unreadable: {path.name}: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Cached JSON is not an object: {path.name}")
    return payload


def _range(
    start_seconds: float,
    end_seconds: float | None,
    *,
    default_span: float | None = None,
    maximum_span: float | None = None,
) -> tuple[float, float | None, bool]:
    start = _finite(start_seconds, "start_seconds", minimum=0.0)
    defaulted = end_seconds is None
    end = None if end_seconds is None else _finite(end_seconds, "end_seconds")
    if end is None and default_span is not None:
        end = start + default_span
    if end is not None and end <= start:
        raise ValueError("end_seconds must be greater than start_seconds")
    if end is not None and maximum_span is not None:
        end = min(end, start + maximum_span)
    return start, end, defaulted


def _overlaps(item: dict[str, Any], start: float, end: float | None) -> bool:
    try:
        item_start = float(item["start_seconds"])
        item_end = float(item["end_seconds"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return item_end > start and (end is None or item_start < end)


def _load_transcript_manifests(
    path: str,
) -> tuple[SourceFingerprint, list[dict[str, Any]], dict[str, Any]]:
    """Load a bounded amount of transcript cache into the MCP process."""

    fingerprint, entry = _source_entry(path)
    candidates = [Path(entry.transcript_manifest_path)]
    ranges_dir = Path(entry.transcript_dir) / "ranges"
    scan_truncated = False
    if ranges_dir.is_dir():
        try:
            for child in ranges_dir.iterdir():
                if len(candidates) >= MAX_TRANSCRIPT_MANIFESTS:
                    scan_truncated = True
                    break
                candidate = child / "manifest.json"
                if child.is_dir() and candidate.is_file():
                    candidates.append(candidate)
        except OSError as error:
            LOGGER.warning("Could not enumerate transcript ranges: %s", _bounded_error(error))
            scan_truncated = True
    candidates = [candidates[0], *sorted(candidates[1:], key=lambda item: str(item))]

    manifests: list[dict[str, Any]] = []
    total_bytes = 0
    skipped = 0
    for candidate in candidates:
        try:
            size = candidate.stat().st_size
        except FileNotFoundError:
            continue
        except OSError as error:
            LOGGER.warning("Could not stat transcript manifest: %s", _bounded_error(error))
            skipped += 1
            scan_truncated = True
            continue
        if size > MAX_TRANSCRIPT_MANIFEST_BYTES:
            LOGGER.warning("Skipping oversized transcript manifest: %s", candidate.name)
            skipped += 1
            scan_truncated = True
            continue
        if total_bytes + size > MAX_TRANSCRIPT_MANIFEST_TOTAL_BYTES:
            scan_truncated = True
            break
        try:
            payload = _read_mapping(candidate)
        except RuntimeError as error:
            LOGGER.warning("Skipping unreadable transcript manifest: %s", _bounded_error(error))
            skipped += 1
            scan_truncated = True
            continue
        if payload is None:
            continue
        total_bytes += size
        cached_fingerprint = payload.get("fingerprint")
        if (
            cached_fingerprint is not None
            and str(cached_fingerprint) != fingerprint.cache_key
        ):
            continue
        status = str(payload.get("status", "")).casefold()
        segments = payload.get("segments")
        if status == "failed" and (not isinstance(segments, list) or not segments):
            continue
        payload = dict(payload)
        payload["_manifest_path"] = str(candidate)
        manifests.append(payload)

    manifests = _select_coherent_manifests(manifests)
    return fingerprint, manifests, {
        "loaded": len(manifests),
        "skipped": skipped,
        "bytes_loaded": total_bytes,
        "truncated": scan_truncated,
        "maximum_manifests": MAX_TRANSCRIPT_MANIFESTS,
    }


def _manifest_cohort(manifest: dict[str, Any]) -> tuple[str | None, str | None]:
    raw_model = manifest.get("model")
    raw_lang = manifest.get("language_requested")
    model = str(raw_model).strip().casefold() if raw_model else None
    lang = str(raw_lang).strip().casefold() if raw_lang else None
    return model, lang


def _select_coherent_manifests(manifests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prevent blending segments from incompatible model/language cohorts.

    Legacy manifests without explicit ``model``/``language_requested`` fields
    remain compatible and are retained when no explicit cohort overrides them.
    """

    if len(manifests) <= 1:
        return manifests
    explicit = [m for m in manifests if _manifest_cohort(m) != (None, None)]
    if not explicit:
        return manifests

    settings = _runtime.settings if _runtime is not None else None
    preferred_model = (
        settings.whisper_model.strip().casefold()
        if settings is not None and settings.whisper_model
        else None
    )
    preferred_backend = (
        settings.resolved_whisper_backend.strip().casefold()
        if settings is not None
        else None
    )

    # Prefer manifests matching active settings' model (and backend if present);
    # otherwise fall back to the newest explicit manifest's cohort.
    pool = explicit
    if preferred_model is not None:
        by_model = [m for m in explicit if _manifest_cohort(m)[0] == preferred_model]
        if by_model:
            pool = by_model
            if preferred_backend is not None:
                by_backend = [
                    m
                    for m in by_model
                    if str(m.get("backend", "")).strip().casefold() == preferred_backend
                ]
                if by_backend:
                    pool = by_backend

    newest = max(pool, key=_manifest_precedence_key)
    winning_cohort = _manifest_cohort(newest)
    return [m for m in manifests if _manifest_cohort(m) in {winning_cohort, (None, None)}]


def _manifest_precedence_key(manifest: dict[str, Any]) -> tuple[str, str]:
    """Newest manifest wins, with path as a deterministic tie-breaker."""

    return (
        str(manifest.get("created_at", "")),
        str(manifest.get("_manifest_path", "")),
    )


def _midpoint_is_claimed(
    intervals: list[tuple[float, float]],
    midpoint: float,
) -> bool:
    if not intervals:
        return False
    index = bisect_right(intervals, (midpoint, math.inf)) - 1
    return index >= 0 and intervals[index][0] <= midpoint <= intervals[index][1]


def _merge_intervals(
    existing: list[tuple[float, float]],
    additions: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    ordered = sorted([*existing, *additions])
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _all_transcript_segments(
    manifests: list[dict[str, Any]],
    *,
    start_seconds: float,
    end_seconds: float | None,
    needle: str | None = None,
    candidate_limit: int = MAX_TRANSCRIPT_CANDIDATES,
) -> tuple[list[dict[str, Any]], bool, int]:
    """Return matching segments while bounding scan and retained candidates."""

    raw_segments: list[dict[str, Any]] = []
    claimed_intervals: list[tuple[float, float]] = []
    scanned = 0
    truncated = False
    for manifest in sorted(manifests, key=_manifest_precedence_key, reverse=True):
        segments = manifest.get("segments", [])
        if not isinstance(segments, list):
            continue
        manifest_intervals: list[tuple[float, float]] = []
        for segment in segments:
            if scanned >= MAX_TRANSCRIPT_SEGMENTS_SCANNED:
                truncated = True
                break
            scanned += 1
            if not isinstance(segment, dict):
                continue
            try:
                start = float(segment["start_seconds"])
                end = float(segment["end_seconds"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            text = re.sub(r"\s+", " ", str(segment.get("text", ""))).strip()
            if not text or not math.isfinite(start) or not math.isfinite(end) or end < start:
                continue
            normalized_segment = {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "text": text,
            }
            if not _overlaps(normalized_segment, start_seconds, end_seconds):
                continue
            midpoint = start + (end - start) / 2.0
            if _midpoint_is_claimed(claimed_intervals, midpoint):
                continue
            manifest_intervals.append((start, end))
            if needle is not None and needle not in text.casefold():
                continue
            if len(raw_segments) >= candidate_limit:
                truncated = True
                break
            raw_segments.append(normalized_segment)
        claimed_intervals = _merge_intervals(claimed_intervals, manifest_intervals)
        if truncated:
            break

    raw_segments.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
    merged: list[dict[str, Any]] = []
    recent_by_text: dict[str, dict[str, Any]] = {}
    for segment in raw_segments:
        normalized = segment["text"].casefold()
        previous = recent_by_text.get(normalized)
        if previous is not None:
            overlap = min(previous["end_seconds"], segment["end_seconds"]) - max(
                previous["start_seconds"], segment["start_seconds"]
            )
            close = abs(previous["start_seconds"] - segment["start_seconds"]) <= 1.5
            if overlap >= -0.25 or close:
                continue
        merged.append(segment)
        recent_by_text[normalized] = segment
    return merged, truncated, scanned


def _select_bounded_segments(
    segments: list[dict[str, Any]],
    *,
    limit: int,
    character_limit: int = MAX_TRANSCRIPT_CHARACTERS,
    allow_text_clipping: bool = True,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Bound both item count and aggregate returned transcript text."""

    selected: list[dict[str, Any]] = []
    character_count = 0
    clipped = False
    for segment in segments:
        if len(selected) >= limit:
            break
        separator_size = 1 if selected else 0
        remaining = character_limit - character_count - separator_size
        if remaining <= 0:
            break
        text = str(segment["text"])
        if len(text) > remaining:
            if not allow_text_clipping:
                break
            clipped_text = (
                "…"
                if remaining == 1
                else text[: remaining - 1].rstrip() + "…"
            )
            selected.append(
                {
                    **segment,
                    "text": clipped_text,
                    "text_truncated": True,
                    "original_text_characters": len(text),
                }
            )
            character_count += separator_size + len(clipped_text)
            clipped = True
            break
        selected.append(segment)
        character_count += separator_size + len(text)
    return selected, clipped or len(selected) < len(segments), clipped


def _search_snippet(text: str, query: str) -> dict[str, Any]:
    """Return a bounded snippet that always retains the matched literal text."""

    match = re.search(re.escape(query), text, flags=re.IGNORECASE)
    if len(text) <= MAX_SEARCH_SNIPPET_CHARACTERS:
        return {"text": text, "text_snippet": False}

    if match is None:
        approximate_start = max(0, text.casefold().find(query.casefold()))
        match_start = min(len(text), approximate_start)
        match_end = min(len(text), match_start + len(query))
    else:
        match_start = match.start()
        match_end = match.end()
    match_length = match_end - match_start
    content_limit = MAX_SEARCH_SNIPPET_CHARACTERS - 2
    context = max(0, content_limit - match_length)
    start = max(0, match_start - context // 2)
    end = min(len(text), start + content_limit)
    start = max(0, end - content_limit)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    snippet = prefix + text[start:end] + suffix
    return {
        "text": snippet,
        "text_snippet": True,
        "original_text_characters": len(text),
    }


def _transcript_not_ready(path: str, fingerprint: SourceFingerprint) -> dict[str, Any]:
    return {
        "path": str(fingerprint.path),
        "cache_key": fingerprint.cache_key,
        "indexed": False,
        "segments": [],
        "text": "",
        "hint": f"Run start_video_index(path={path!r}) or transcribe_video first.",
    }


mcp = MCPServer(
    "Local Video MCP",
    description="Bounded, cache-backed analysis of local video files up to three hours.",
    instructions=(
        "Use start_video_index for heavy work, poll get_job_status, then read "
        "scene/audio/transcript results in bounded ranges. Source videos are read-only."
    ),
    log_level="WARNING",
)


@mcp.tool()
def list_videos(folder: str, max_results: int = 500) -> list[dict[str, Any]]:
    """List local videos recursively without modifying the folder."""

    try:
        limit = max(1, min(int(max_results), 5000))
        settings = _runtime.settings if _runtime is not None else Settings.from_env()
        root = validate_source_path(
            folder,
            allowed_roots=settings.allowed_source_roots,
            require_allowed_roots=settings.require_allowed_roots,
            must_be_file=False,
        )
        if root.is_file():
            if root.suffix.casefold() not in VIDEO_EXTENSIONS:
                return []
            info = inspect_local_component(root)
            return [
                {
                    "name": root.name,
                    "path": str(root),
                    "size_bytes": info.st_size,
                    "mtime_ns": info.st_mtime_ns,
                }
            ]
        if not root.is_dir():
            return []

        videos: list[dict[str, Any]] = []
        pending = [root]
        while pending:
            current = pending.pop()
            try:
                reject_link_components(current)
                children = sorted(current.iterdir(), key=lambda path: path.name)
            except OSError:
                continue
            directories = []
            for child in children:
                try:
                    info = inspect_local_component(child)
                except OSError:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    if child.name.casefold() not in IGNORED_DIRECTORY_NAMES:
                        directories.append(child)
                elif stat.S_ISREG(info.st_mode) and child.suffix.casefold() in VIDEO_EXTENSIONS:
                    videos.append(
                        {
                            "name": child.name,
                            "path": str(child),
                            "size_bytes": info.st_size,
                            "mtime_ns": info.st_mtime_ns,
                        }
                    )
                    if len(videos) >= limit:
                        return videos
            pending.extend(reversed(directories))
        return videos
    except Exception as error:
        LOGGER.warning("list_videos failed: %s", _bounded_error(error))
        return []


@mcp.tool()
def get_video_info(path: str, force: bool = False) -> dict[str, Any]:
    """Return ffprobe metadata, using the fingerprinted persistent cache."""

    try:
        return get_runtime().media.get_video_info(path, force=bool(force))
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_video_frame(
    path: str,
    timestamp_seconds: float,
    force: bool = False,
) -> Image:
    """Return one independently fast-seeked frame at an absolute timestamp."""

    try:
        frame = get_runtime().media.get_video_frame(
            path,
            _finite(timestamp_seconds, "timestamp_seconds", minimum=0.0),
            force=bool(force),
        )
        return Image(path=frame)
    except Exception as error:
        LOGGER.warning("get_video_frame failed: %s", _bounded_error(error))
        raise RuntimeError(_bounded_error(error)) from error


@mcp.tool()
def get_video_contact_sheet(
    path: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    frame_count: int = 12,
    columns: int = 4,
    force: bool = False,
) -> Image:
    """Build a ranged sheet from N independent timestamp-based fast seeks."""

    try:
        sheet = get_runtime().media.get_video_contact_sheet(
            path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            frame_count=frame_count,
            columns=columns,
            force=bool(force),
        )
        return Image(path=sheet)
    except Exception as error:
        LOGGER.warning("get_video_contact_sheet failed: %s", _bounded_error(error))
        raise RuntimeError(_bounded_error(error)) from error


@mcp.tool()
def start_video_index(
    path: str,
    language: str = "auto",
    transcribe: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Queue full indexing and immediately return a persistent job_id."""

    try:
        validate_language(language)
        return get_runtime().jobs.start_index(
            path,
            language=language,
            transcribe=bool(transcribe),
            force=bool(force),
        )
    except Exception as error:
        return _error(error)


@mcp.tool()
def transcribe_video(
    path: str,
    language: str = "auto",
    start_seconds: float = 0.0,
    duration_seconds: float = 0.0,
    force: bool = False,
) -> dict[str, Any]:
    """Queue chunked transcription; this never transcribes inside the MCP request."""

    try:
        validate_language(language)
        start = _finite(start_seconds, "start_seconds", minimum=0.0)
        duration = _finite(duration_seconds, "duration_seconds", minimum=0.0)
        end = None if duration == 0 else start + duration
        payload = get_runtime().jobs.start_transcription(
            path,
            start_seconds=start,
            end_seconds=end,
            language=language,
            force=bool(force),
        )
        payload["message"] = "Transcription runs in an isolated background worker."
        return payload
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Read current persistent progress for a background job."""

    try:
        return get_runtime().jobs.get_status(validate_job_id(job_id))
    except Exception as error:
        return _error(error)


@mcp.tool()
def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """List recent background jobs, newest first."""

    try:
        return get_runtime().jobs.list_jobs(limit)
    except Exception as error:
        return [{"error": _bounded_error(error), "error_type": type(error).__name__}]


@mcp.tool()
def cancel_job(job_id: str) -> dict[str, Any]:
    """Persist cancellation and terminate the verified worker process tree."""

    try:
        return get_runtime().jobs.cancel(validate_job_id(job_id))
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_scene_index(
    path: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    max_samples: int = 200,
) -> dict[str, Any]:
    """Read a bounded range of the cached scene/sample index."""

    try:
        start, end, _ = _range(start_seconds, end_seconds)
        fingerprint, entry = _source_entry(path)
        payload = _read_mapping(Path(entry.scene_index_path))
        if payload is None:
            return {
                "path": str(fingerprint.path),
                "cache_key": fingerprint.cache_key,
                "indexed": False,
                "samples": [],
                "representative_timestamps": [],
                "hint": "Run start_video_index first.",
            }
        limit = max(1, min(int(max_samples), 500))
        samples = [
            item
            for item in payload.get("samples", [])
            if isinstance(item, dict)
            and float(item.get("timestamp_seconds", -1)) >= start
            and (end is None or float(item.get("timestamp_seconds", math.inf)) < end)
        ]
        representatives = [
            float(value)
            for value in payload.get("representative_timestamps", [])
            if float(value) >= start and (end is None or float(value) < end)
        ]
        return {
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "indexed": True,
            "method": payload.get("method"),
            "duration_seconds": payload.get("duration_seconds"),
            "range": {"start_seconds": start, "end_seconds": end},
            "representative_timestamps": representatives[:limit],
            "samples": samples[:limit],
            "truncated": len(samples) > limit or len(representatives) > limit,
            "errors": payload.get("errors", []),
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_audio_activity(
    path: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    max_windows: int = 300,
) -> dict[str, Any]:
    """Read cached speech/silence intervals and bounded loudness windows."""

    try:
        start, end, _ = _range(start_seconds, end_seconds)
        fingerprint, entry = _source_entry(path)
        payload = _read_mapping(Path(entry.audio_activity_path))
        if payload is None:
            return {
                "path": str(fingerprint.path),
                "cache_key": fingerprint.cache_key,
                "indexed": False,
                "hint": "Run start_video_index first.",
            }
        limit = max(1, min(int(max_windows), 1000))
        windows = [
            item
            for item in payload.get("activity_windows", [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]
        silences = [
            item
            for item in payload.get("silence_intervals", [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]
        speech = [
            item
            for item in payload.get("speech_intervals", [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]
        return {
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "indexed": True,
            "status": payload.get("status"),
            "duration_seconds": payload.get("duration_seconds"),
            "range": {"start_seconds": start, "end_seconds": end},
            "summary": payload.get("summary", {}),
            "loudness": payload.get("loudness", {}),
            "silence_intervals": silences[:limit],
            "speech_intervals": speech[:limit],
            "activity_windows": windows[:limit],
            "truncated": any(len(items) > limit for items in (silences, speech, windows)),
            "errors": payload.get("errors", []),
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_transcript(
    path: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    max_segments: int = 200,
) -> dict[str, Any]:
    """Read at most 30 minutes/250 cached transcript segments, never the whole file."""

    try:
        start, end, defaulted = _range(
            start_seconds,
            end_seconds,
            default_span=DEFAULT_TRANSCRIPT_WINDOW_SECONDS,
            maximum_span=MAX_TRANSCRIPT_WINDOW_SECONDS,
        )
        assert end is not None
        fingerprint, manifests, manifest_scan = _load_transcript_manifests(path)
        if not manifests:
            return _transcript_not_ready(path, fingerprint)
        limit = max(1, min(int(max_segments), MAX_TRANSCRIPT_SEGMENTS))
        matching, segment_scan_truncated, segments_scanned = _all_transcript_segments(
            manifests,
            start_seconds=start,
            end_seconds=end,
            candidate_limit=min(MAX_TRANSCRIPT_CANDIDATES, limit * 8 + 1),
        )
        selected, selection_truncated, clipped_segment = _select_bounded_segments(
            matching,
            limit=limit,
        )
        truncated = bool(
            selection_truncated
            or segment_scan_truncated
            or manifest_scan["truncated"]
        )
        return {
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "indexed": True,
            "range": {
                "start_seconds": start,
                "end_seconds": end,
                "default_window_used": defaulted,
                "maximum_window_seconds": MAX_TRANSCRIPT_WINDOW_SECONDS,
            },
            "segments": selected,
            "text": " ".join(item["text"] for item in selected),
            "segment_count": len(selected),
            "truncated": truncated,
            "next_start_seconds": (
                selected[-1]["end_seconds"]
                if truncated
                and selected
                and not clipped_segment
                and not segment_scan_truncated
                and not manifest_scan["truncated"]
                else None
            ),
            "contains_clipped_segment": clipped_segment,
            "continuation_unavailable_reason": (
                "clipped_segment"
                if clipped_segment
                else "bounded_cache_scan"
                if segment_scan_truncated or manifest_scan["truncated"]
                else None
            ),
            "manifest_precedence": "newest_segment_coverage",
            "manifest_statuses": sorted(
                {str(manifest.get("status", "unknown")) for manifest in manifests}
            ),
            "failed_chunks": sum(int(manifest.get("failed_chunks", 0)) for manifest in manifests),
            "manifests_loaded": manifest_scan["loaded"],
            "manifests_skipped": manifest_scan["skipped"],
            "manifest_scan_truncated": manifest_scan["truncated"],
            "segments_scanned": segments_scanned,
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def search_transcript(
    path: str,
    query: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search cached timestamped transcript segments and return bounded matches."""

    try:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        if len(query) > MAX_SEARCH_QUERY_RAW_CHARACTERS:
            raise ValueError(
                f"raw query must be at most {MAX_SEARCH_QUERY_RAW_CHARACTERS} characters"
            )
        normalized_query = re.sub(r"\s+", " ", query).strip()
        needle = normalized_query.casefold()
        if not needle:
            raise ValueError("query must not be empty")
        if len(normalized_query) > MAX_SEARCH_QUERY_CHARACTERS:
            raise ValueError(
                f"query must be at most {MAX_SEARCH_QUERY_CHARACTERS} characters"
            )
        start, end, _ = _range(start_seconds, end_seconds)
        fingerprint, manifests, manifest_scan = _load_transcript_manifests(path)
        if not manifests:
            response = _transcript_not_ready(path, fingerprint)
            response["query"] = normalized_query
            response["matches"] = []
            return response
        bounded = max(1, min(int(limit), 100))
        matches, segment_scan_truncated, segments_scanned = _all_transcript_segments(
            manifests,
            start_seconds=start,
            end_seconds=end,
            needle=needle,
            candidate_limit=min(MAX_TRANSCRIPT_CANDIDATES, bounded * 8 + 1),
        )
        snippets = [
            {**segment, **_search_snippet(str(segment["text"]), normalized_query)}
            for segment in matches
        ]
        selected, selection_truncated, _ = _select_bounded_segments(
            snippets,
            limit=bounded,
            allow_text_clipping=False,
        )
        truncated = bool(
            selection_truncated
            or segment_scan_truncated
            or manifest_scan["truncated"]
        )
        return {
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "query": normalized_query,
            "range": {"start_seconds": start, "end_seconds": end},
            "matches": selected,
            "match_count_returned": len(selected),
            "truncated": truncated,
            "manifest_precedence": "newest_segment_coverage",
            "manifests_loaded": manifest_scan["loaded"],
            "manifests_skipped": manifest_scan["skipped"],
            "manifest_scan_truncated": manifest_scan["truncated"],
            "segments_scanned": segments_scanned,
        }
    except Exception as error:
        return _error(error)


_MAX_SYNC_TAKE_QA_SECONDS = 120.0
_MAX_COMPARE_TAKES = 20


def _audio_qa_not_ready(
    path: str,
    fingerprint: SourceFingerprint,
    *,
    audio_stream: int,
) -> dict[str, Any]:
    return {
        "schema_version": AUDIO_QA_SCHEMA_VERSION,
        "ready": False,
        "status": "not_ready",
        "path": str(fingerprint.path),
        "cache_key": fingerprint.cache_key,
        "audio_stream": int(audio_stream),
        "message": (
            f"Cached Audio QA not found for audio_stream={audio_stream}. "
            "Call start_audio_qa(path, audio_stream=...) first."
        ),
        "next_action": {
            "tool": "start_audio_qa",
            "arguments": {"path": path, "audio_stream": int(audio_stream)},
        },
    }


def _normalize_text_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.casefold())).strip()


def _score_voice_take(
    qa: dict[str, Any],
    *,
    transcript_manifests: list[dict[str, Any]],
    reference_text: str | None,
) -> dict[str, Any]:
    """Score a single voice take separating technical quality from speech fluency.

    Raw unnormalized loudness is intentionally NOT used as the primary ranking
    criterion; instead ``loudness_match_gain_db`` is reported for loudness-matched
    comparison/mastering.
    """

    status = str(qa.get("status", "unknown"))
    metrics = qa.get("metrics") or {}
    defects = list(qa.get("defects") or [])
    warnings = list(qa.get("warnings") or [])
    target_eval = qa.get("target_evaluation") or {}

    technical_score = 100.0
    disqualifiers: list[str] = []
    penalties: list[dict[str, Any]] = []

    if status == "no_audio":
        technical_score = 0.0
        disqualifiers.append("no_audio")
    else:
        defect_codes = [str(d.get("code", "")) for d in defects]
        warning_codes = [str(w.get("code", "")) for w in warnings]

        if "corrupted_samples" in defect_codes:
            technical_score -= 60.0
            disqualifiers.append("corrupted_samples")
            penalties.append({"code": "corrupted_samples", "delta": -60.0})
        if "silence_only" in warning_codes:
            technical_score -= 80.0
            disqualifiers.append("silence_only")
            penalties.append({"code": "silence_only", "delta": -80.0})
        if "digital_clipping" in defect_codes:
            technical_score -= 45.0
            disqualifiers.append("digital_clipping")
            penalties.append({"code": "digital_clipping", "delta": -45.0})
        if "phase_inversion" in defect_codes:
            technical_score -= 45.0
            disqualifiers.append("phase_inversion")
            penalties.append({"code": "phase_inversion", "delta": -45.0})

        if "mains_hum" in defect_codes:
            technical_score -= 25.0
            penalties.append({"code": "mains_hum_confirmed", "delta": -25.0})
        elif "mains_hum" in warning_codes:
            technical_score -= 12.0
            penalties.append({"code": "mains_hum_probable", "delta": -12.0})

        if "dc_offset" in defect_codes:
            technical_score -= 15.0
            penalties.append({"code": "dc_offset", "delta": -15.0})
        elif "dc_offset_mild" in warning_codes:
            technical_score -= 4.0
            penalties.append({"code": "dc_offset_mild", "delta": -4.0})

        if "severe_channel_imbalance" in defect_codes:
            technical_score -= 20.0
            penalties.append({"code": "severe_channel_imbalance", "delta": -20.0})
        elif "channel_imbalance" in warning_codes:
            technical_score -= 8.0
            penalties.append({"code": "channel_imbalance", "delta": -8.0})

        jump_count = int(metrics.get("loudness_jump_count") or 0)
        if jump_count > 0:
            jump_pen = min(15.0, float(jump_count) * 5.0)
            technical_score -= jump_pen
            penalties.append({"code": "loudness_jumps", "count": jump_count, "delta": -jump_pen})

        snr_info = metrics.get("noise_and_snr") or {}
        est_snr = snr_info.get("estimated_snr_db")
        if isinstance(est_snr, (int, float)) and math.isfinite(est_snr):
            if est_snr < 15.0:
                technical_score -= 15.0
                penalties.append({"code": "low_estimated_snr", "value": est_snr, "delta": -15.0})
            elif est_snr < 22.0:
                technical_score -= 6.0
                penalties.append({"code": "moderate_estimated_snr", "value": est_snr, "delta": -6.0})

        if "probable_intersample_clipping" in warning_codes:
            technical_score -= 6.0
            penalties.append({"code": "probable_intersample_clipping", "delta": -6.0})

        # Loudness is only an advisory normalization offset, never the primary criterion.
        loudness_delta = target_eval.get("loudness_delta_db")
        if isinstance(loudness_delta, (int, float)) and math.isfinite(loudness_delta):
            if abs(loudness_delta) > 12.0:
                technical_score -= 2.0
                penalties.append(
                    {
                        "code": "extreme_gain_offset_advisory",
                        "value": loudness_delta,
                        "delta": -2.0,
                    }
                )

    technical_score = round(max(0.0, min(100.0, technical_score)), 2)

    # Speech & fluency layer (strictly separated; never faked if transcript is absent).
    stream_info = qa.get("stream_info") or {}
    duration_seconds = float(stream_info.get("duration_seconds") or 0.0)
    total_pause_seconds = float(metrics.get("total_pause_seconds") or 0.0)
    pause_ratio = (
        round(min(1.0, total_pause_seconds / duration_seconds), 3)
        if duration_seconds > 0.0
        else None
    )

    if transcript_manifests:
        segments, _, _ = _all_transcript_segments(
            transcript_manifests,
            start_seconds=0.0,
            end_seconds=None,
            candidate_limit=5000,
        )
        full_text = " ".join(
            str(seg.get("text", "")).strip() for seg in segments if str(seg.get("text", "")).strip()
        )
        words = full_text.split()
        speaking_seconds = max(0.1, duration_seconds - total_pause_seconds) if duration_seconds > 0 else 0.0
        wpm = round((len(words) / speaking_seconds) * 60.0, 1) if speaking_seconds > 0 and words else None
        logprobs = [
            float(seg["avg_logprob"])
            for seg in segments
            if isinstance(seg.get("avg_logprob"), (int, float)) and math.isfinite(float(seg["avg_logprob"]))
        ]
        mean_logprob = round(sum(logprobs) / len(logprobs), 3) if logprobs else None
        ref_similarity: float | None = None
        if reference_text and reference_text.strip():
            norm_ref = _normalize_text_for_match(reference_text)
            norm_hyp = _normalize_text_for_match(full_text)
            if norm_ref:
                ref_similarity = round(
                    SequenceMatcher(None, norm_ref, norm_hyp).ratio(), 4
                )

        speech_score = 100.0
        if ref_similarity is not None:
            speech_score = round(ref_similarity * 100.0, 2)
        elif mean_logprob is not None and mean_logprob < -0.6:
            speech_score = round(max(0.0, 100.0 + (mean_logprob + 0.6) * 50.0), 2)

        speech_and_fluency: dict[str, Any] = {
            "status": "evaluated",
            "speech_score": speech_score,
            "word_count": len(words),
            "words_per_minute": wpm,
            "mean_avg_logprob": mean_logprob,
            "reference_similarity": ref_similarity,
            "pause_ratio": pause_ratio,
        }
    else:
        speech_and_fluency = {
            "status": "not_evaluated",
            "reason": "No cached transcript found for this take.",
            "speech_score": None,
            "pause_ratio": pause_ratio,
        }

    # Composite ranking key: non-disqualified always beat disqualified;
    # technical_score is primary; speech_score refines when evaluated.
    speech_component = (
        float(speech_and_fluency["speech_score"])
        if speech_and_fluency.get("speech_score") is not None
        else technical_score
    )
    combined_score = round(
        0.70 * technical_score + 0.30 * speech_component,
        2,
    )
    if disqualifiers:
        combined_score = min(combined_score, 49.0)

    return {
        "disqualified": len(disqualifiers) > 0,
        "disqualifiers": disqualifiers,
        "technical_score": technical_score,
        "technical_penalties": penalties,
        "speech_and_fluency": speech_and_fluency,
        "combined_score": combined_score,
        "loudness_match_gain_db": target_eval.get("recommended_gain_db"),
        "integrated_lufs": metrics.get("integrated_lufs"),
        "true_peak_dbtp": metrics.get("true_peak_dbtp"),
        "estimated_snr_db": (metrics.get("noise_and_snr") or {}).get("estimated_snr_db"),
        "hum_detected": bool((metrics.get("mains_hum") or {}).get("detected", False)),
        "clipping_confirmed": bool((metrics.get("clipping") or {}).get("confirmed", False)),
    }


@mcp.tool()
def start_audio_qa(
    path: str,
    audio_stream: int = 0,
    target_profile: str = "voiceover",
    window_seconds: float = 1.0,
    long_pause_seconds: float = 1.5,
    force: bool = False,
) -> dict[str, Any]:
    """Queue background streaming Audio QA (LUFS, True Peak, clipping, hum, SNR, phase).

    Supports both audio-only files (WAV/MP3/FLAC/M4A/OGG/OPUS) and multi-track
    video containers (MP4/MKV/MOV/WEBM/AVI).
    """

    try:
        runtime = get_runtime()
        payload = runtime.jobs.start_audio_qa(
            path,
            audio_stream=int(audio_stream),
            target_profile=target_profile,
            window_seconds=float(window_seconds),
            long_pause_seconds=float(long_pause_seconds),
            force=bool(force),
        )
        payload["schema_version"] = AUDIO_QA_SCHEMA_VERSION
        return payload
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_audio_qa(
    path: str,
    audio_stream: int = 0,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    max_events: int = 200,
    max_windows: int = 300,
) -> dict[str, Any]:
    """Read cached Audio QA results for one audio stream with bounded range pagination."""

    try:
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        start, end, _ = _range(start_seconds, end_seconds)
        bounded_events = max(1, min(int(max_events), 1000))
        bounded_windows = max(1, min(int(max_windows), 1000))

        fingerprint, entry = _source_entry(path)
        cache_path = audio_qa_cache_path(entry, stream_idx)
        payload = _read_mapping(cache_path)
        if payload is None or str(payload.get("fingerprint", "")) != fingerprint.cache_key:
            return _audio_qa_not_ready(path, fingerprint, audio_stream=stream_idx)

        all_defects = [
            item
            for item in (payload.get("defects") or [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]
        all_warnings = [
            item
            for item in (payload.get("warnings") or [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]
        all_windows = [
            item
            for item in (payload.get("windows") or [])
            if isinstance(item, dict) and _overlaps(item, start, end)
        ]

        defects_page = all_defects[:bounded_events]
        warnings_page = all_warnings[:bounded_events]
        windows_page = all_windows[:bounded_windows]

        truncated = (
            len(all_defects) > len(defects_page)
            or len(all_warnings) > len(warnings_page)
            or len(all_windows) > len(windows_page)
        )
        next_start_seconds: float | None = None
        if len(all_windows) > len(windows_page) and windows_page:
            next_start_seconds = float(windows_page[-1]["end_seconds"])

        return {
            "schema_version": payload.get("schema_version", AUDIO_QA_SCHEMA_VERSION),
            "ready": True,
            "status": payload.get("status", "complete"),
            "has_audio": payload.get("has_audio", True),
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "audio_stream": stream_idx,
            "target_profile": payload.get("target_profile"),
            "stream_info": payload.get("stream_info"),
            "metrics": payload.get("metrics"),
            "target_evaluation": payload.get("target_evaluation"),
            "range": {"start_seconds": start, "end_seconds": end},
            "defects": defects_page,
            "defect_count_total": len(all_defects),
            "warnings": warnings_page,
            "warning_count_total": len(all_warnings),
            "loudness_jumps": [
                j
                for j in (payload.get("loudness_jumps") or [])
                if isinstance(j, dict)
                and float(j.get("timestamp_seconds", -1.0)) >= start
                and (end is None or float(j.get("timestamp_seconds", -1.0)) <= end)
            ][:bounded_events],
            "low_energy_pauses": payload.get("low_energy_pauses"),
            "windows": windows_page,
            "window_count_total": len(all_windows),
            "truncated": truncated,
            "next_start_seconds": next_start_seconds,
            "performance": payload.get("performance"),
            "errors": payload.get("errors", []),
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def compare_voice_takes(
    paths: list[str],
    reference_text: str | None = None,
    audio_stream: int = 0,
    target_profile: str = "voiceover",
    max_takes: int = 20,
) -> dict[str, Any]:
    """Compare multiple voice takes using loudness-normalized technical QA and speech fluency.

    Technical defects (clipping, phase inversion, mains hum, DC offset, low SNR)
    are scored separately from speech fluency and transcript match.  Raw loudness
    is never used as the primary quality criterion.
    """

    try:
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths must be a non-empty list of file paths")
        bounded_max = max(1, min(int(max_takes), _MAX_COMPARE_TAKES))
        if len(paths) > bounded_max:
            raise ValueError(f"At most {bounded_max} takes can be compared per call")
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        profile = normalize_target_profile(target_profile)
        runtime = get_runtime()

        # Validate every path upfront before running any FFmpeg/cache work so
        # a rejected path leaves zero side effects.
        validated_entries = [_source_entry(raw_path) for raw_path in paths]

        takes: list[dict[str, Any]] = []
        not_ready_paths: list[str] = []

        for fingerprint, entry in validated_entries:
            cache_path = audio_qa_cache_path(entry, stream_idx)
            qa_payload = _read_mapping(cache_path)
            cache_valid = (
                qa_payload is not None
                and str(qa_payload.get("fingerprint", "")) == fingerprint.cache_key
                and str(qa_payload.get("target_profile", "")) == profile
                and qa_payload.get("status") in {"complete", "no_audio"}
            )
            if not cache_valid:
                # Probe duration first so MCP stdio never hangs on long recordings.
                probed = runtime.audio_qa._probe_audio_stream(
                    fingerprint.path,
                    audio_stream=stream_idx,
                )
                if probed is not None and probed.duration_seconds > _MAX_SYNC_TAKE_QA_SECONDS:
                    not_ready_paths.append(str(fingerprint.path))
                    takes.append(
                        {
                            "path": str(fingerprint.path),
                            "cache_key": fingerprint.cache_key,
                            "qa_status": "not_ready",
                            "duration_seconds": round(probed.duration_seconds, 3),
                            "message": (
                                f"Take exceeds {_MAX_SYNC_TAKE_QA_SECONDS:.0f}s sync limit; "
                                "call start_audio_qa(path) first."
                            ),
                            "combined_score": -1.0,
                            "disqualified": True,
                        }
                    )
                    continue
                qa_payload = runtime.audio_qa.analyze(
                    fingerprint.path,
                    audio_stream=stream_idx,
                    target_profile=profile,
                )

            assert qa_payload is not None
            _, manifests, _ = _load_transcript_manifests(str(fingerprint.path))
            score_info = _score_voice_take(
                qa_payload,
                transcript_manifests=manifests,
                reference_text=reference_text,
            )
            takes.append(
                {
                    "path": str(fingerprint.path),
                    "cache_key": fingerprint.cache_key,
                    "qa_status": str(qa_payload.get("status", "complete")),
                    "duration_seconds": (qa_payload.get("stream_info") or {}).get("duration_seconds"),
                    **score_info,
                }
            )

        evaluated = [t for t in takes if t["qa_status"] != "not_ready"]
        evaluated.sort(
            key=lambda item: (
                not bool(item["disqualified"]),
                float(item["combined_score"]),
                float(item["technical_score"]),
            ),
            reverse=True,
        )
        ranked = [
            {"rank": idx + 1, **item}
            for idx, item in enumerate(evaluated)
        ]
        pending = [t for t in takes if t["qa_status"] == "not_ready"]

        return {
            "schema_version": AUDIO_QA_SCHEMA_VERSION,
            "target_profile": profile,
            "audio_stream": stream_idx,
            "reference_text_provided": bool(reference_text and reference_text.strip()),
            "ranking_policy": (
                "Hard technical disqualifiers (clipping, phase inversion, corrupted samples, silence) "
                "rank below clean takes; loudness is reported as loudness_match_gain_db rather than "
                "used as a primary quality criterion."
            ),
            "best_take": ranked[0]["path"] if ranked and not ranked[0]["disqualified"] else None,
            "ranked_takes": ranked,
            "pending_takes": pending,
            "not_ready_count": len(not_ready_paths),
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_video_quality_report(
    path: str,
    audio_stream: int = 0,
    max_events: int = 100,
) -> dict[str, Any]:
    """Assemble a unified technical quality report from cached metadata, Audio QA, scenes, and transcript.

    Missing or uncomputed components are explicitly listed under
    ``components_missing`` and ``unverified_checks`` — never reported as passed.
    """

    try:
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        bounded_events = max(1, min(int(max_events), 500))

        fingerprint, entry = _source_entry(path)
        components_available: list[str] = []
        components_missing: list[str] = []
        unverified_checks: list[str] = []
        next_actions: list[dict[str, Any]] = []

        # 1. Metadata
        metadata = _read_mapping(entry.metadata_path)
        if metadata is not None and str(metadata.get("fingerprint", "")) == fingerprint.cache_key:
            components_available.append("metadata")
            video_dur = metadata.get("video_duration_seconds")
            audio_dur = metadata.get("audio_duration_seconds")
            av_mismatch = (
                round(abs(float(video_dur) - float(audio_dur)), 3)
                if isinstance(video_dur, (int, float))
                and isinstance(audio_dur, (int, float))
                and math.isfinite(float(video_dur))
                and math.isfinite(float(audio_dur))
                else None
            )
            video_summary: dict[str, Any] | None = {
                "duration_seconds": metadata.get("duration_seconds"),
                "video_duration_seconds": video_dur,
                "audio_duration_seconds": audio_dur,
                "av_duration_mismatch_seconds": av_mismatch,
                "width": metadata.get("width"),
                "height": metadata.get("height"),
                "fps": metadata.get("fps"),
                "is_vfr": metadata.get("is_vfr"),
                "video_codec": metadata.get("video_codec"),
                "audio_codec": metadata.get("audio_codec"),
                "audio_stream_count": len(metadata.get("audio_streams") or []),
            }
        else:
            components_missing.append("metadata")
            unverified_checks.extend(["video_codec_and_resolution", "vfr_check", "av_duration_sync"])
            video_summary = None
            next_actions.append({"tool": "get_video_info", "arguments": {"path": path}})

        # 2. Audio QA (or legacy audio-activity fallback, clearly marked unverified for LUFS/TruePeak)
        qa_path = audio_qa_cache_path(entry, stream_idx)
        audio_qa = _read_mapping(qa_path)
        audio_defects: list[dict[str, Any]] = []
        audio_warnings: list[dict[str, Any]] = []
        if audio_qa is not None and str(audio_qa.get("fingerprint", "")) == fingerprint.cache_key:
            components_available.append(f"audio_qa_a{stream_idx}")
            audio_defects = list(audio_qa.get("defects") or [])[:bounded_events]
            audio_warnings = list(audio_qa.get("warnings") or [])[:bounded_events]
            audio_summary: dict[str, Any] | None = {
                "source": "audio_qa",
                "status": audio_qa.get("status"),
                "audio_stream": stream_idx,
                "target_profile": audio_qa.get("target_profile"),
                "stream_info": audio_qa.get("stream_info"),
                "metrics": audio_qa.get("metrics"),
                "target_evaluation": audio_qa.get("target_evaluation"),
                "defect_count": len(audio_qa.get("defects") or []),
                "warning_count": len(audio_qa.get("warnings") or []),
            }
        else:
            components_missing.append(f"audio_qa_a{stream_idx}")
            unverified_checks.extend(
                [
                    "lufs_loudness",
                    "true_peak_dbtp",
                    "digital_clipping",
                    "mains_hum_50_60hz",
                    "stereo_phase_and_balance",
                    "snr_and_noise_floor",
                ]
            )
            next_actions.append(
                {
                    "tool": "start_audio_qa",
                    "arguments": {"path": path, "audio_stream": stream_idx},
                }
            )
            legacy_audio = _read_mapping(entry.audio_activity_path)
            if (
                legacy_audio is not None
                and str(legacy_audio.get("fingerprint", "")) == fingerprint.cache_key
            ):
                components_available.append("legacy_audio_activity")
                audio_summary = {
                    "source": "legacy_audio_activity_only",
                    "note": "Legacy silence/RMS index only; LUFS, True Peak, clipping, hum, and phase are NOT verified.",
                    "status": legacy_audio.get("status"),
                    "has_audio": legacy_audio.get("has_audio"),
                    "silence_interval_count": len(legacy_audio.get("silence_intervals") or []),
                }
            else:
                audio_summary = None

        # 3. Scene Index
        scene_index = _read_mapping(entry.scene_index_path)
        if scene_index is not None and str(scene_index.get("fingerprint", "")) == fingerprint.cache_key:
            components_available.append("scene_index")
            scene_summary: dict[str, Any] | None = {
                "sample_count": len(scene_index.get("samples") or []),
                "scene_change_count": len(scene_index.get("scene_changes") or []),
                "errors": scene_index.get("errors", []),
            }
        else:
            components_missing.append("scene_index")
            unverified_checks.append("scene_index")
            scene_summary = None

        # 4. Transcript
        _, manifests, manifest_scan = _load_transcript_manifests(path)
        if manifests:
            components_available.append("transcript")
            primary = manifests[0]
            transcript_summary: dict[str, Any] | None = {
                "status": primary.get("status"),
                "backend": primary.get("backend"),
                "model": primary.get("model"),
                "language_detected": primary.get("language_detected"),
                "total_chunks": primary.get("total_chunks"),
                "completed_chunks": primary.get("completed_chunks"),
                "failed_chunks": primary.get("failed_chunks"),
                "segment_count": len(primary.get("segments") or []),
                "manifests_loaded": manifest_scan["loaded"],
            }
        else:
            components_missing.append("transcript")
            unverified_checks.append("transcript_completeness")
            transcript_summary = None

        # Video-level warnings from metadata (e.g., VFR or A/V duration mismatch).
        video_warnings: list[dict[str, Any]] = []
        if video_summary is not None:
            if video_summary.get("is_vfr") is True:
                video_warnings.append(
                    {
                        "code": "variable_frame_rate",
                        "severity": "medium",
                        "confidence": "confirmed",
                        "message": "Video stream uses variable frame rate (VFR); may cause A/V drift in NLE editors.",
                    }
                )
            mismatch = video_summary.get("av_duration_mismatch_seconds")
            if isinstance(mismatch, (int, float)) and mismatch >= 0.5:
                video_warnings.append(
                    {
                        "code": "av_duration_mismatch",
                        "severity": "medium",
                        "confidence": "confirmed",
                        "value": mismatch,
                        "message": f"Video and audio stream durations differ by {mismatch:.2f}s.",
                    }
                )

        # 5. Voice enhancement artifacts (optional, never marks report incomplete when absent)
        voice_enhancements: list[dict[str, Any]] = []
        enhanced_dir = entry.root / "enhanced"
        if enhanced_dir.is_dir():
            for manifest_file in sorted(enhanced_dir.glob(f"enhanced-a{stream_idx}-*.json")):
                enh = _read_mapping(manifest_file)
                if enh is not None and str(enh.get("fingerprint", "")) == fingerprint.cache_key:
                    voice_enhancements.append(
                        {
                            "profile": enh.get("profile"),
                            "status": enh.get("status"),
                            "backend_used": enh.get("backend_used"),
                            "loudnorm_mode": enh.get("loudnorm_mode"),
                            "output_wav_path": enh.get("output_wav_path"),
                            "exported_wav_path": enh.get("exported_wav_path"),
                            "post_qa_summary": enh.get("post_qa_summary"),
                            "warning_count": len(enh.get("warnings") or []),
                        }
                    )
        if voice_enhancements:
            components_available.append(f"voice_enhancement_a{stream_idx}")

        return {
            "schema_version": AUDIO_QA_SCHEMA_VERSION,
            "path": str(fingerprint.path),
            "cache_key": fingerprint.cache_key,
            "audio_stream": stream_idx,
            "complete": len(components_missing) == 0,
            "components_available": components_available,
            "components_missing": components_missing,
            "unverified_checks": unverified_checks,
            "video_summary": video_summary,
            "audio_summary": audio_summary,
            "scene_summary": scene_summary,
            "transcript_summary": transcript_summary,
            "voice_enhancements": voice_enhancements,
            "defects": audio_defects,
            "warnings": [*video_warnings, *audio_warnings][:bounded_events],
            "next_actions": next_actions,
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def start_voice_enhance(
    path: str,
    audio_stream: int = 0,
    profile: str = "voiceover",
    backend: str = "ffmpeg_afftdn",
    custom_params: dict[str, Any] | None = None,
    export_wav_path: str | None = None,
    overwrite: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Queue background voice enhancement and 2-pass loudnorm mastering to a DaVinci Resolve WAV.

    Profiles: ``light``, ``voiceover`` (-16 LUFS), ``youtube`` (-14 LUFS), ``custom``.
    Backends: ``ffmpeg_afftdn`` (default) or ``deepfilternet3`` (requires standalone CLI;
    never silently falls back on error).
    """

    try:
        runtime = get_runtime()
        payload = runtime.jobs.start_voice_enhance(
            path,
            audio_stream=int(audio_stream),
            profile=profile,
            backend=backend,
            custom_params=custom_params,
            export_wav_path=export_wav_path,
            overwrite=bool(overwrite),
            force=bool(force),
        )
        payload["schema_version"] = VOICE_ENHANCE_SCHEMA_VERSION
        return payload
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_voice_enhancement(
    path: str,
    audio_stream: int = 0,
    profile: str = "voiceover",
) -> dict[str, Any]:
    """Read persisted voice enhancement parameters, WAV paths, and post-QA results."""

    try:
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        prof = normalize_enhance_profile(profile)
        fingerprint, entry = _source_entry(path)
        manifest_file = enhancement_manifest_path(
            entry, audio_stream=stream_idx, profile=prof
        )
        payload = _read_mapping(manifest_file)
        if payload is None or str(payload.get("fingerprint", "")) != fingerprint.cache_key:
            return {
                "schema_version": VOICE_ENHANCE_SCHEMA_VERSION,
                "ready": False,
                "status": "not_ready",
                "path": str(fingerprint.path),
                "cache_key": fingerprint.cache_key,
                "audio_stream": stream_idx,
                "profile": prof,
                "message": (
                    f"No cached voice enhancement for audio_stream={stream_idx}, profile='{prof}'. "
                    "Call start_voice_enhance(path, ...) first."
                ),
                "next_action": {
                    "tool": "start_voice_enhance",
                    "arguments": {
                        "path": path,
                        "audio_stream": stream_idx,
                        "profile": prof,
                    },
                },
            }
        return {
            "ready": True,
            **payload,
        }
    except Exception as error:
        return _error(error)


@mcp.tool()
def compare_audio_versions(
    original_path: str,
    processed_path: str | None = None,
    audio_stream: int = 0,
    profile: str = "voiceover",
    processed_audio_stream: int = 0,
    target_profile: str = "voiceover",
) -> dict[str, Any]:
    """Run loudness-matched A/B comparison between original and enhanced audio versions.

    When ``processed_path`` is omitted, compares against the cached enhanced WAV
    for ``(audio_stream, profile)``.
    """

    try:
        stream_idx = int(audio_stream)
        proc_stream_idx = int(processed_audio_stream)
        if stream_idx < 0 or proc_stream_idx < 0:
            raise ValueError("audio_stream indices must be >= 0")
        runtime = get_runtime()
        orig_fp, orig_entry = _source_entry(original_path)

        allow_cache_proc = False
        target_proc_path: Path
        if processed_path is None or not str(processed_path).strip():
            prof = normalize_enhance_profile(profile)
            manifest_file = enhancement_manifest_path(
                orig_entry, audio_stream=stream_idx, profile=prof
            )
            enh = _read_mapping(manifest_file)
            if (
                enh is None
                or str(enh.get("fingerprint", "")) != orig_fp.cache_key
                or not isinstance(enh.get("output_wav_path"), str)
                or not Path(enh["output_wav_path"]).is_file()
            ):
                return {
                    "schema_version": VOICE_ENHANCE_SCHEMA_VERSION,
                    "ready": False,
                    "status": "not_ready",
                    "original_path": str(orig_fp.path),
                    "audio_stream": stream_idx,
                    "profile": prof,
                    "message": (
                        f"No cached enhanced WAV found for profile='{prof}'. "
                        "Run start_voice_enhance first or pass processed_path explicitly."
                    ),
                }
            target_proc_path = Path(enh["output_wav_path"])
            allow_cache_proc = True
            proc_stream_idx = 0
        else:
            # Explicit user path must pass VIDEO_MCP_ALLOWED_ROOTS validation.
            proc_fp, _ = _source_entry(processed_path)
            target_proc_path = proc_fp.path

        return runtime.audio_comparator.compare(
            orig_fp.path,
            target_proc_path,
            original_audio_stream=stream_idx,
            processed_audio_stream=proc_stream_idx,
            target_profile=target_profile,
            allow_processed_cache_artifact=allow_cache_proc,
        )
    except Exception as error:
        return _error(error)


@mcp.tool()
def get_video_mcp_status() -> dict[str, Any]:
    """Return non-secret local dependency/configuration status for diagnostics."""

    try:
        runtime = get_runtime()
        settings = runtime.settings
        return {
            "status": "ready",
            "python_version": sys.version.split()[0],
            "project_root": str(settings.project_root),
            "cache_dir": str(settings.cache_dir),
            "ffmpeg": shutil.which(settings.ffmpeg_bin),
            "ffprobe": shutil.which(settings.ffprobe_bin),
            "whisper_backend": settings.whisper_backend,
            "whisper_model": settings.whisper_model,
            "openai_whisper_installed": importlib.util.find_spec("whisper") is not None,
            "faster_whisper_installed": importlib.util.find_spec("faster_whisper") is not None,
            "transcription_chunk_seconds": settings.transcription_chunk_seconds,
            "transcription_overlap_seconds": settings.transcription_overlap_seconds,
            "max_index_workers": settings.max_index_workers,
            "power": detect_power_state(settings).to_dict(),
            "deepfilternet3": runtime.deepfilter.diagnostics(),
            "offline_mode": settings.offline,
            "allowed_roots_enforced": bool(
                settings.allowed_source_roots or settings.require_allowed_roots
            ),
            "allowed_source_roots": [str(p) for p in settings.allowed_source_roots],
            "recent_jobs": runtime.jobs.list_jobs(limit=5),
        }
    except Exception as error:
        return _error(error)


def main() -> int:
    """Run stdio MCP and always stop supervised child processes on exit."""

    _configure_logging()
    try:
        # Eagerly initialize runtime on startup so expired jobs from a crashed
        # prior instance are reconciled/adopted immediately.
        get_runtime()
        mcp.run("stdio")
        return 0
    except KeyboardInterrupt:
        LOGGER.info("Local Video MCP interrupted")
        return 0
    except BaseExceptionGroup:
        LOGGER.exception("MCP transport stopped with an exception group")
        return 1
    except Exception:
        LOGGER.exception("MCP transport stopped unexpectedly")
        return 1
    finally:
        shutdown_runtime()


__all__ = [
    "Runtime",
    "cancel_job",
    "compare_audio_versions",
    "compare_voice_takes",
    "get_audio_activity",
    "get_audio_qa",
    "get_job_status",
    "get_runtime",
    "get_scene_index",
    "get_transcript",
    "get_video_contact_sheet",
    "get_video_frame",
    "get_video_info",
    "get_video_mcp_status",
    "get_video_quality_report",
    "get_voice_enhancement",
    "list_jobs",
    "list_videos",
    "main",
    "mcp",
    "search_transcript",
    "shutdown_runtime",
    "start_audio_qa",
    "start_video_index",
    "start_voice_enhance",
    "transcribe_video",
]

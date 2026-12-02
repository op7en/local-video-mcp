"""Chunked, cache-backed local video transcription.

This module deliberately keeps long-running inference outside the MCP request
layer.  It is synchronous so a job worker can own it, report progress and be
terminated as a process when cancellation must interrupt model inference.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import find_spec
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Protocol
import uuid
import wave


logger = logging.getLogger(__name__)


from .security import FFMPEG_INPUT_FORMATS
from .resources import detect_power_state
from .security import FFMPEG_DEFAULT_MAX_ALLOC_BYTES, validate_source_path

try:
    from .cache import (
        atomic_write_json as _project_atomic_write_json,
        replace_file as _project_replace_file,
    )
except ImportError:  # Allows the module to remain usable during partial installs.
    _project_atomic_write_json = None
    _project_replace_file = None


ProgressCallback = Callable[[dict[str, Any]], None]
CancelCheck = Callable[[], bool]


class CommandResultLike(Protocol):
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    peak_rss_bytes: int | None
    timed_out: bool
    cancelled: bool

    @property
    def ok(self) -> bool: ...


class CommandRunnerLike(Protocol):
    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float | None = None,
        cancel_requested: CancelCheck | None = None,
        cwd: Path | None = None,
    ) -> CommandResultLike: ...


class TranscriptionCancelled(RuntimeError):
    """Raised after a cancelled run has published its partial manifest."""


@dataclass(frozen=True, slots=True)
class TranscriptionChunk:
    """One extraction window and the non-overlapping interval it owns.

    ``start_seconds``/``end_seconds`` describe the overlapping audio extraction.
    ``core_start_seconds``/``core_end_seconds`` partition the requested range.
    A segment is owned by the chunk whose core contains the segment midpoint.
    """

    index: int
    start_seconds: float
    end_seconds: float
    core_start_seconds: float
    core_end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _finite_float(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def build_chunks(
    start_seconds: float,
    end_seconds: float,
    chunk_seconds: float = 180,
    overlap_seconds: float = 5,
) -> list[TranscriptionChunk]:
    """Partition a range into overlapping extraction windows.

    Adjacent extraction windows overlap by ``overlap_seconds``.  Their ownership
    boundary is the midpoint of that overlap, making all core windows contiguous
    and non-overlapping.  An empty range produces no chunks.
    """

    start = _finite_float(start_seconds, "start_seconds")
    end = _finite_float(end_seconds, "end_seconds")
    size = _finite_float(chunk_seconds, "chunk_seconds")
    overlap = _finite_float(overlap_seconds, "overlap_seconds")

    if start < 0:
        raise ValueError("start_seconds must be >= 0")
    if end < start:
        raise ValueError("end_seconds must be >= start_seconds")
    if size <= 0:
        raise ValueError("chunk_seconds must be > 0")
    if overlap < 0:
        raise ValueError("overlap_seconds must be >= 0")
    if overlap >= size:
        raise ValueError("overlap_seconds must be smaller than chunk_seconds")
    if end == start:
        return []

    extraction_windows: list[tuple[float, float]] = []
    cursor = start
    epsilon = 1e-9

    while cursor < end - epsilon:
        window_end = min(cursor + size, end)
        extraction_windows.append((cursor, window_end))
        if window_end >= end - epsilon:
            break
        cursor = window_end - overlap

    boundaries: list[float] = [start]
    for previous, following in zip(extraction_windows, extraction_windows[1:]):
        previous_end = previous[1]
        following_start = following[0]
        boundaries.append((previous_end + following_start) / 2.0)
    boundaries.append(end)

    return [
        TranscriptionChunk(
            index=index,
            start_seconds=window_start,
            end_seconds=window_end,
            core_start_seconds=boundaries[index],
            core_end_seconds=boundaries[index + 1],
        )
        for index, (window_start, window_end) in enumerate(extraction_windows)
    ]


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _mapping_float(
    mapping: Mapping[str, Any],
    *keys: str,
    default: float | None = None,
) -> float | None:
    for key in keys:
        if key not in mapping:
            continue
        try:
            value = float(mapping[key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return default


def _chunk_mapping(result: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = result.get("chunk")
    return nested if isinstance(nested, Mapping) else result


def merge_chunk_segments(
    chunk_results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge timestamped chunk results while removing overlap duplicates.

    Segments emitted by :func:`transcribe_chunks` already use absolute source
    timestamps.  For test doubles/backends that provide only ``start``/``end``,
    local timestamps are offset by the extraction start unless the result sets
    ``timestamps_absolute``.
    """

    candidates: list[dict[str, Any]] = []
    core_ends: list[float] = []
    successful_cores: list[tuple[float, float]] = []

    for order, result in enumerate(chunk_results):
        if not isinstance(result, Mapping):
            continue

        chunk = _chunk_mapping(result)
        chunk_start = _mapping_float(chunk, "start_seconds", default=0.0) or 0.0
        chunk_end = _mapping_float(chunk, "end_seconds", default=math.inf)
        core_start = _mapping_float(
            chunk,
            "core_start_seconds",
            default=chunk_start,
        )
        core_end = _mapping_float(
            chunk,
            "core_end_seconds",
            default=chunk_end,
        )
        if core_start is None:
            core_start = chunk_start
        if core_end is None:
            core_end = chunk_end if chunk_end is not None else math.inf
        core_ends.append(core_end)

        raw_segments = result.get("segments", [])
        if not isinstance(raw_segments, Sequence) or isinstance(
            raw_segments,
            (str, bytes, bytearray),
        ):
            continue
        status = str(result.get("status", "completed")).casefold()
        if status not in {"error", "failed", "cancelled", "canceled"}:
            successful_cores.append((core_start, core_end))

        timestamps_absolute = bool(result.get("timestamps_absolute", False))
        for segment_order, raw_segment in enumerate(raw_segments):
            if not isinstance(raw_segment, Mapping):
                continue

            has_explicit_absolute_keys = (
                "start_seconds" in raw_segment or "end_seconds" in raw_segment
            )
            segment_start = _mapping_float(raw_segment, "start_seconds", "start")
            segment_end = _mapping_float(raw_segment, "end_seconds", "end")
            if segment_start is None or segment_end is None:
                continue
            if not (timestamps_absolute or has_explicit_absolute_keys):
                segment_start += chunk_start
                segment_end += chunk_start

            if chunk_end is not None and math.isfinite(chunk_end):
                segment_start = max(segment_start, chunk_start)
                segment_end = min(segment_end, chunk_end)
            if segment_end < segment_start:
                continue

            text = re.sub(r"\s+", " ", str(raw_segment.get("text", ""))).strip()
            if not text:
                continue

            midpoint = (segment_start + segment_end) / 2.0
            candidates.append(
                {
                    "start_seconds": segment_start,
                    "end_seconds": segment_end,
                    "text": text,
                    "_normalised_text": _normalise_text(text),
                    "_midpoint": midpoint,
                    "_core_start": core_start,
                    "_core_end": core_end,
                    "_result_order": order,
                    "_segment_order": segment_order,
                }
            )

    if not candidates:
        return []

    last_core_end = max(core_ends, default=-math.inf)
    owned: list[dict[str, Any]] = []
    epsilon = 1e-6
    for candidate in candidates:
        midpoint = candidate["_midpoint"]
        core_start = candidate["_core_start"]
        core_end = candidate["_core_end"]
        is_last_core = abs(core_end - last_core_end) <= epsilon
        belongs = midpoint >= core_start - epsilon and (
            midpoint < core_end - epsilon
            or (is_last_core and midpoint <= core_end + epsilon)
        )
        has_successful_owner = any(
            midpoint >= owner_start - epsilon
            and (
                midpoint < owner_end - epsilon
                or (
                    abs(owner_end - last_core_end) <= epsilon
                    and midpoint <= owner_end + epsilon
                )
            )
            for owner_start, owner_end in successful_cores
        )
        # If the owning neighbour failed, retain speech available in this
        # chunk's overlap instead of manufacturing a needless transcript gap.
        if belongs or not has_successful_owner:
            owned.append(candidate)

    owned.sort(
        key=lambda item: (
            item["start_seconds"],
            item["end_seconds"],
            item["_result_order"],
            item["_segment_order"],
        )
    )

    merged: list[dict[str, Any]] = []
    for candidate in owned:
        duplicate = False
        for previous in reversed(merged[-4:]):
            if previous["_normalised_text"] != candidate["_normalised_text"]:
                continue
            temporal_overlap = min(
                previous["end_seconds"],
                candidate["end_seconds"],
            ) - max(
                previous["start_seconds"],
                candidate["start_seconds"],
            )
            # Repeated short words are common in natural speech.  Only discard
            # equal text when the timestamp intervals themselves overlap.
            if temporal_overlap >= -0.05:
                duplicate = True
                break
        if not duplicate:
            merged.append(candidate)

    return [
        {
            "start_seconds": round(item["start_seconds"], 3),
            "end_seconds": round(item["end_seconds"], 3),
            "text": item["text"],
        }
        for item in merged
    ]


class OpenAIWhisperBackend:
    """Lazy CPU adapter for the locally installed ``openai-whisper`` package."""

    name = "openai-whisper"

    def __init__(
        self,
        model_name: str,
        model_dir: str | Path,
        *,
        local_files_only: bool = False,
        word_timestamps: bool = False,
    ) -> None:
        self.model_name = str(model_name)
        self.model_dir = Path(model_dir)
        self.local_files_only = bool(local_files_only)
        self.word_timestamps = bool(word_timestamps)
        self._model: Any | None = None
        self._model_load_error: Exception | None = None
        self._model_lock = threading.Lock()

    def _load_model(self) -> Any:
        try:
            import whisper
        except ImportError as error:
            raise RuntimeError(
                "openai-whisper is not installed in the project virtual environment"
            ) from error

        self.model_dir.mkdir(parents=True, exist_ok=True)
        if self.local_files_only:
            expected_pt = self.model_dir / f"{self.model_name}.pt"
            direct_path = Path(self.model_name)
            if not expected_pt.is_file() and not direct_path.is_file():
                raise RuntimeError(
                    f"Offline mode is enabled and local Whisper weights were not found at {expected_pt}"
                )
        return whisper.load_model(
            self.model_name,
            device="cpu",
            download_root=str(self.model_dir),
        )

    def _get_model(self) -> Any:
        if self._model_load_error is not None:
            raise RuntimeError(
                "OpenAI Whisper model loading previously failed"
            ) from self._model_load_error
        if self._model is None:
            with self._model_lock:
                if self._model_load_error is not None:
                    raise RuntimeError(
                        "OpenAI Whisper model loading previously failed"
                    ) from self._model_load_error
                if self._model is None:
                    try:
                        self._model = self._load_model()
                    except Exception as error:
                        self._model_load_error = error
                        raise
        return self._model

    def transcribe(self, audio_path: str | Path, language: str = "auto") -> dict[str, Any]:
        whisper_language = None if language.lower() == "auto" else language
        result = self._get_model().transcribe(
            str(Path(audio_path)),
            language=whisper_language,
            verbose=None,
            fp16=False,
            condition_on_previous_text=False,
        )
        segments = [
            {
                "start_seconds": float(segment["start"]),
                "end_seconds": float(segment["end"]),
                "text": str(segment.get("text", "")).strip(),
            }
            for segment in result.get("segments", [])
            if isinstance(segment, Mapping)
        ]
        return {
            "detected_language": result.get("language"),
            "text": str(result.get("text", "")).strip(),
            "segments": segments,
        }


class FasterWhisperBackend:
    """Optional lazy CPU/int8 adapter for ``faster-whisper``."""

    name = "faster-whisper"

    def __init__(
        self,
        model_name: str,
        model_dir: str | Path,
        *,
        compute_type: str = "int8",
        cpu_threads: int | None = None,
        local_files_only: bool = False,
        vad_filter: bool = False,
        word_timestamps: bool = False,
    ) -> None:
        self.model_name = str(model_name)
        self.model_dir = Path(model_dir)
        self.compute_type = compute_type
        self.cpu_threads = int(cpu_threads) if cpu_threads is not None else None
        self.local_files_only = bool(local_files_only)
        self.vad_filter = bool(vad_filter)
        self.word_timestamps = bool(word_timestamps)
        self._model: Any | None = None
        self._model_load_error: Exception | None = None
        self._model_lock = threading.Lock()

    def _load_model(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "faster-whisper was requested but is not installed; install the "
                "optional requirements-faster-whisper.txt inside the project venv"
            ) from error

        self.model_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "device": "cpu",
            "compute_type": self.compute_type,
            "download_root": str(self.model_dir),
            # Public models do not need credentials.  Explicit False prevents
            # huggingface_hub from consulting a user's stored token.
            "use_auth_token": False,
        }
        if self.cpu_threads is not None and self.cpu_threads > 0:
            kwargs["cpu_threads"] = self.cpu_threads
        if self.local_files_only:
            kwargs["local_files_only"] = True
        return WhisperModel(self.model_name, **kwargs)

    def _get_model(self) -> Any:
        if self._model_load_error is not None:
            raise RuntimeError(
                "Faster Whisper model loading previously failed"
            ) from self._model_load_error
        if self._model is None:
            with self._model_lock:
                if self._model_load_error is not None:
                    raise RuntimeError(
                        "Faster Whisper model loading previously failed"
                    ) from self._model_load_error
                if self._model is None:
                    try:
                        self._model = self._load_model()
                    except Exception as error:
                        self._model_load_error = error
                        raise
        return self._model

    def transcribe(self, audio_path: str | Path, language: str = "auto") -> dict[str, Any]:
        whisper_language = None if language.lower() == "auto" else language
        transcribe_kwargs: dict[str, Any] = {
            "language": whisper_language,
            "beam_size": 1,
            "condition_on_previous_text": False,
        }
        if self.vad_filter:
            transcribe_kwargs["vad_filter"] = True
        if self.word_timestamps:
            transcribe_kwargs["word_timestamps"] = True
        segment_iterator, info = self._get_model().transcribe(
            str(Path(audio_path)),
            **transcribe_kwargs,
        )
        segments: list[dict[str, Any]] = []
        for segment in segment_iterator:
            entry: dict[str, Any] = {
                "start_seconds": float(segment.start),
                "end_seconds": float(segment.end),
                "text": str(segment.text).strip(),
            }
            avg_logprob = getattr(segment, "avg_logprob", None)
            if isinstance(avg_logprob, (int, float)) and math.isfinite(avg_logprob):
                entry["avg_logprob"] = round(float(avg_logprob), 4)
            no_speech_prob = getattr(segment, "no_speech_prob", None)
            if isinstance(no_speech_prob, (int, float)) and math.isfinite(no_speech_prob):
                entry["no_speech_prob"] = round(float(no_speech_prob), 4)
            raw_words = getattr(segment, "words", None)
            if self.word_timestamps and raw_words:
                entry["words"] = [
                    {
                        "start_seconds": float(w.start),
                        "end_seconds": float(w.end),
                        "word": str(w.word),
                        **(
                            {"probability": round(float(w.probability), 4)}
                            if isinstance(getattr(w, "probability", None), (int, float))
                            else {}
                        ),
                    }
                    for w in raw_words
                ]
            segments.append(entry)
        return {
            "detected_language": getattr(info, "language", None),
            "text": " ".join(segment["text"] for segment in segments).strip(),
            "segments": segments,
        }


def create_backend(settings: Any, model_dir: str | Path) -> Any:
    """Create the configured backend without loading model weights."""

    backend_name = str(getattr(settings, "whisper_backend", "openai-whisper"))
    backend_name = backend_name.strip().lower().replace("_", "-")
    model_name = str(getattr(settings, "whisper_model", "base"))
    offline = bool(getattr(settings, "offline", False))
    vad_filter = bool(getattr(settings, "whisper_vad_filter", True))
    word_timestamps = bool(getattr(settings, "whisper_word_timestamps", False))
    power_threads = detect_power_state(settings).cpu_threads

    if backend_name in {"openai", "openai-whisper", "whisper"}:
        return OpenAIWhisperBackend(
            model_name,
            model_dir,
            local_files_only=offline,
            word_timestamps=word_timestamps,
        )
    if backend_name in {"faster", "faster-whisper"}:
        compute_type = str(getattr(settings, "faster_whisper_compute_type", "int8"))
        return FasterWhisperBackend(
            model_name,
            model_dir,
            compute_type=compute_type,
            cpu_threads=power_threads,
            local_files_only=offline,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
        )
    if backend_name == "auto":
        if find_spec("faster_whisper") is not None:
            compute_type = str(getattr(settings, "faster_whisper_compute_type", "int8"))
            return FasterWhisperBackend(
                model_name,
                model_dir,
                compute_type=compute_type,
                cpu_threads=power_threads,
                local_files_only=offline,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
            )
        return OpenAIWhisperBackend(
            model_name,
            model_dir,
            local_files_only=offline,
            word_timestamps=word_timestamps,
        )
    raise ValueError(
        "Unsupported whisper_backend. Expected 'openai-whisper', "
        "'faster-whisper', or 'auto'"
    )


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if _project_atomic_write_json is not None:
        _project_atomic_write_json(path, data)
        return

    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if _project_replace_file is not None:
            _project_replace_file(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary JSON file %s", temporary)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True, slots=True)
class _TranscriptPaths:
    fingerprint: str
    transcript_dir: Path
    manifest_path: Path
    chunks_dir: Path
    temp_dir: Path


def _fallback_fingerprint(source: Path) -> str:
    stat = source.stat()
    canonical = {
        "path": str(source).casefold() if os.name == "nt" else str(source),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    identity = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(identity.encode("utf-8")).hexdigest()


def _transcript_paths(cache_dir: Any, source: Path) -> _TranscriptPaths:
    if hasattr(cache_dir, "for_source"):
        fingerprint, entry = cache_dir.for_source(source)
        return _TranscriptPaths(
            fingerprint=str(getattr(fingerprint, "cache_key", fingerprint)),
            transcript_dir=Path(entry.transcript_dir),
            manifest_path=Path(entry.transcript_manifest_path),
            chunks_dir=Path(entry.transcript_chunks_dir),
            temp_dir=Path(entry.temp_dir),
        )

    if all(
        hasattr(cache_dir, attribute)
        for attribute in (
            "transcript_dir",
            "transcript_manifest_path",
            "transcript_chunks_dir",
            "temp_dir",
        )
    ):
        return _TranscriptPaths(
            fingerprint=_fallback_fingerprint(source),
            transcript_dir=Path(cache_dir.transcript_dir),
            manifest_path=Path(cache_dir.transcript_manifest_path),
            chunks_dir=Path(cache_dir.transcript_chunks_dir),
            temp_dir=Path(cache_dir.temp_dir),
        )

    root = Path(cache_dir)
    transcript_dir = root / "transcript"
    return _TranscriptPaths(
        fingerprint=_fallback_fingerprint(source),
        transcript_dir=transcript_dir,
        manifest_path=transcript_dir / "transcript.json",
        chunks_dir=transcript_dir / "chunks",
        temp_dir=root / "temp",
    )


def _run_command(
    runner: CommandRunnerLike,
    argv: Sequence[str],
    *,
    timeout_seconds: float | None,
    cancel_check: CancelCheck | None,
) -> CommandResultLike:
    return runner.run(
        [str(argument) for argument in argv],
        timeout_seconds=timeout_seconds,
        cancel_requested=cancel_check,
    )


def _ffprobe_bin(ffmpeg_bin: str) -> str:
    candidate = Path(ffmpeg_bin)
    name = candidate.name.lower()
    if name in {"ffmpeg", "ffmpeg.exe"}:
        replacement = "ffprobe.exe" if name.endswith(".exe") else "ffprobe"
        if candidate.parent == Path("."):
            return replacement
        return str(candidate.with_name(replacement))
    return "ffprobe"


def _probe_duration(
    source: Path,
    settings: Any,
    runner: CommandRunnerLike,
    cancel_check: CancelCheck | None,
) -> float:
    ffprobe = str(
        getattr(
            settings,
            "ffprobe_bin",
            _ffprobe_bin(str(getattr(settings, "ffmpeg_bin", "ffmpeg"))),
        )
    )
    max_alloc = str(
        int(
            getattr(
                settings,
                "ffmpeg_max_alloc_bytes",
                FFMPEG_DEFAULT_MAX_ALLOC_BYTES,
            )
        )
    )
    result = _run_command(
        runner,
        [
            ffprobe,
            "-v",
            "error",
            "-max_alloc",
            max_alloc,
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FFMPEG_INPUT_FORMATS,
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(source),
        ],
        timeout_seconds=float(getattr(settings, "ffprobe_timeout_seconds", 30.0)),
        cancel_check=cancel_check,
    )
    if result.cancelled:
        raise TranscriptionCancelled("Video probing was cancelled")
    if result.timed_out:
        raise RuntimeError("ffprobe timed out while reading video duration")
    if result.returncode != 0:
        error = _bounded_error(result.stderr or "ffprobe failed")
        raise RuntimeError(error)
    try:
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError("ffprobe did not return a valid video duration") from error
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Video duration must be positive")
    return duration


def _timestamp_argument(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _bounded_error(value: Any, limit: int = 2000) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        text = "Unknown transcription error"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _cancel_requested(cancel_check: CancelCheck | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        logger.exception("Transcription cancellation callback failed; cancelling safely")
        return True


def _is_cancellation_exception(error: BaseException) -> bool:
    name = type(error).__name__.lower()
    return "cancelled" in name or "canceled" in name


def _emit_progress(
    progress: ProgressCallback | None,
    *,
    stage: str,
    processed_chunks: int,
    total_chunks: int,
    completed_chunks: int = 0,
    failed_chunks: int = 0,
    chunk: TranscriptionChunk | None = None,
    detail: str | None = None,
) -> None:
    if progress is None:
        return
    payload: dict[str, Any] = {
        "stage": stage,
        "processed_chunks": processed_chunks,
        "completed_chunks": completed_chunks,
        "failed_chunks": failed_chunks,
        "total_chunks": total_chunks,
        "progress": (
            100.0
            if total_chunks == 0
            else 100.0 * processed_chunks / total_chunks
        ),
    }
    if chunk is not None:
        payload["chunk"] = chunk.as_dict()
    if detail:
        payload["detail"] = detail
    try:
        progress(payload)
    except Exception:
        logger.exception("Transcription progress callback failed")


def _configuration_key(
    *,
    fingerprint: str,
    backend_name: str,
    model_name: str,
    language: str,
    chunk_seconds: float,
    overlap_seconds: float,
    audio_stream: int = 0,
) -> str:
    payload: dict[str, Any] = {
        "fingerprint": fingerprint,
        "backend": backend_name,
        "model": model_name,
        "language": language.lower(),
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
    }
    if audio_stream != 0:
        payload["audio_stream"] = audio_stream
    serialised = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(serialised.encode("utf-8")).hexdigest()[:16]


def _wav_frame_count(wav_path: Path) -> int | None:
    """Return PCM frame count for real WAV files, catching 78-byte empty Lavf headers.

    Returns ``None`` only for non-WAVE test stubs that do not contain a RIFF/WAVE
    signature so synthetic unit-test doubles remain compatible.
    """

    size = wav_path.stat().st_size
    if size <= 44:
        return 0
    try:
        with wave.open(str(wav_path), "rb") as handle:
            return int(handle.getnframes())
    except wave.Error:
        with wav_path.open("rb") as raw:
            header = raw.read(12)
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            raise RuntimeError("FFmpeg produced a malformed WAV chunk")
        return None


def _chunk_cache_filename(
    chunk: TranscriptionChunk,
    configuration_key: str,
) -> str:
    """Return a compact identity that remains below legacy Windows MAX_PATH.

    The JSON payload is still validated against every explicit chunk boundary
    before reuse, so shortening timestamp fields into a digest does not weaken
    cache correctness.
    """

    boundary_payload = json.dumps(
        chunk.as_dict(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    boundary_key = sha256(boundary_payload).hexdigest()[:12]
    return f"c{chunk.index:04d}-{boundary_key}-{configuration_key}.json"


def _cached_chunk_matches(
    payload: Mapping[str, Any],
    chunk: TranscriptionChunk,
    configuration_key: str,
) -> bool:
    if payload.get("status") != "completed":
        return False
    if payload.get("configuration_key") != configuration_key:
        return False
    cached = _chunk_mapping(payload)
    expected = chunk.as_dict()
    for name in (
        "index",
        "start_seconds",
        "end_seconds",
        "core_start_seconds",
        "core_end_seconds",
    ):
        try:
            if abs(float(cached[name]) - float(expected[name])) > 1e-6:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return isinstance(payload.get("segments"), list)


def _absolute_segments(
    backend_result: Mapping[str, Any],
    chunk: TranscriptionChunk,
) -> list[dict[str, Any]]:
    absolute: list[dict[str, Any]] = []
    raw_segments = backend_result.get("segments", [])
    if not isinstance(raw_segments, Sequence) or isinstance(
        raw_segments,
        (str, bytes, bytearray),
    ):
        return absolute

    for raw_segment in raw_segments:
        if not isinstance(raw_segment, Mapping):
            continue
        local_start = _mapping_float(raw_segment, "start_seconds", "start")
        local_end = _mapping_float(raw_segment, "end_seconds", "end")
        if local_start is None or local_end is None:
            continue
        start = max(chunk.start_seconds, chunk.start_seconds + local_start)
        end = min(chunk.end_seconds, chunk.start_seconds + local_end)
        if end < start:
            continue
        text = re.sub(r"\s+", " ", str(raw_segment.get("text", ""))).strip()
        if not text:
            continue
        entry: dict[str, Any] = {
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "text": text,
        }
        if isinstance(raw_segment.get("avg_logprob"), (int, float)):
            entry["avg_logprob"] = round(float(raw_segment["avg_logprob"]), 4)
        if isinstance(raw_segment.get("no_speech_prob"), (int, float)):
            entry["no_speech_prob"] = round(float(raw_segment["no_speech_prob"]), 4)
        raw_words = raw_segment.get("words")
        if isinstance(raw_words, list) and raw_words:
            abs_words = []
            for word in raw_words:
                if not isinstance(word, Mapping):
                    continue
                w_start = _mapping_float(word, "start_seconds", "start")
                w_end = _mapping_float(word, "end_seconds", "end")
                if w_start is None or w_end is None:
                    continue
                w_entry: dict[str, Any] = {
                    "start_seconds": round(max(chunk.start_seconds, chunk.start_seconds + w_start), 3),
                    "end_seconds": round(min(chunk.end_seconds, chunk.start_seconds + w_end), 3),
                    "word": str(word.get("word", "")),
                }
                if isinstance(word.get("probability"), (int, float)):
                    w_entry["probability"] = round(float(word["probability"]), 4)
                abs_words.append(w_entry)
            if abs_words:
                entry["words"] = abs_words
        absolute.append(entry)
    return absolute


def transcribe_chunks(
    path: str | Path,
    cache_dir: Any,
    settings: Any,
    runner: CommandRunnerLike,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    language: str = "auto",
    progress: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
    model_dir_override: str | Path | None = None,
    force: bool = False,
    audio_stream: int = 0,
) -> dict[str, Any]:
    """Transcribe a bounded source range in independent, resumable chunks.

    FFmpeg extraction failures and model failures are persisted per chunk and do
    not abort later chunks.  Cancellation is different: a partial manifest is
    published atomically and :class:`TranscriptionCancelled` is raised so the job
    owner cannot accidentally mark the work complete. ``model_dir_override`` is
    an internal escape hatch for tooling that isolates result cache directories
    but must keep model blob paths short on Windows.
    """

    if isinstance(audio_stream, bool) or not isinstance(audio_stream, int) or audio_stream < 0:
        raise ValueError("audio_stream must be a non-negative integer")
    source = validate_source_path(
        path,
        allowed_roots=getattr(settings, "allowed_source_roots", ()),
        require_allowed_roots=bool(getattr(settings, "require_allowed_roots", False)),
        must_be_file=True,
    )

    requested_start = _finite_float(start_seconds, "start_seconds")
    if requested_start < 0:
        raise ValueError("start_seconds must be >= 0")
    requested_end = (
        _probe_duration(source, settings, runner, cancel_check)
        if end_seconds is None
        else _finite_float(end_seconds, "end_seconds")
    )
    if requested_end <= requested_start:
        raise ValueError("end_seconds must be greater than start_seconds")

    chunk_seconds = _finite_float(
        getattr(settings, "transcription_chunk_seconds", 180),
        "transcription_chunk_seconds",
    )
    overlap_seconds = _finite_float(
        getattr(settings, "transcription_overlap_seconds", 5),
        "transcription_overlap_seconds",
    )
    chunk_timeout = getattr(settings, "transcription_chunk_timeout_seconds", None)
    if chunk_timeout is not None:
        chunk_timeout = _finite_float(
            chunk_timeout,
            "transcription_chunk_timeout_seconds",
        )
        if chunk_timeout <= 0:
            raise ValueError("transcription_chunk_timeout_seconds must be > 0")

    chunks = build_chunks(
        requested_start,
        requested_end,
        chunk_seconds,
        overlap_seconds,
    )
    paths = _transcript_paths(cache_dir, source)
    paths.transcript_dir.mkdir(parents=True, exist_ok=True)
    paths.chunks_dir.mkdir(parents=True, exist_ok=True)
    paths.temp_dir.mkdir(parents=True, exist_ok=True)

    model_dir = (
        Path(model_dir_override)
        if model_dir_override is not None
        else Path(
            getattr(
                settings,
                "whisper_model_dir",
                paths.transcript_dir.parent / "models",
            )
        )
    )
    backend = create_backend(settings, model_dir)
    configuration_key = _configuration_key(
        fingerprint=paths.fingerprint,
        backend_name=backend.name,
        model_name=backend.model_name,
        language=language,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        audio_stream=audio_stream,
    )

    # Keep this deliberately short: project roots with Cyrillic/spaces plus a
    # 64-character cache key can otherwise cross legacy Windows MAX_PATH.
    run_temp_dir = paths.temp_dir / f"tr-{uuid.uuid4().hex[:12]}"
    run_temp_dir.mkdir(parents=False, exist_ok=False)
    ffmpeg_bin = str(getattr(settings, "ffmpeg_bin", "ffmpeg"))
    chunk_results: list[dict[str, Any]] = []
    chunk_summaries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    detected_languages: list[str] = []
    completed_chunks = 0
    processed_chunks = 0
    cancellation_error: Exception | None = None

    _emit_progress(
        progress,
        stage="transcription_started",
        processed_chunks=0,
        total_chunks=len(chunks),
        completed_chunks=0,
        failed_chunks=0,
    )

    try:
        for chunk in chunks:
            if _cancel_requested(cancel_check):
                cancellation_error = TranscriptionCancelled("Transcription cancelled")
                break

            chunk_name = _chunk_cache_filename(chunk, configuration_key)
            chunk_path = paths.chunks_dir / chunk_name
            cached = None if force else _read_json(chunk_path)
            if cached is not None and _cached_chunk_matches(
                cached,
                chunk,
                configuration_key,
            ):
                chunk_results.append(cached)
                completed_chunks += 1
                processed_chunks += 1
                detected = cached.get("detected_language")
                if detected and str(detected) not in detected_languages:
                    detected_languages.append(str(detected))
                chunk_summaries.append(
                    {
                        **chunk.as_dict(),
                        "status": "cached",
                        "segment_count": len(cached.get("segments", [])),
                        "cache_file": chunk_name,
                    }
                )
                _emit_progress(
                    progress,
                    stage="chunk_cached",
                    processed_chunks=processed_chunks,
                    total_chunks=len(chunks),
                    completed_chunks=completed_chunks,
                    failed_chunks=len(errors),
                    chunk=chunk,
                )
                continue

            wav_path = run_temp_dir / f"c{chunk.index:04d}.wav"
            _emit_progress(
                progress,
                stage="extracting_audio",
                processed_chunks=processed_chunks,
                total_chunks=len(chunks),
                completed_chunks=completed_chunks,
                failed_chunks=len(errors),
                chunk=chunk,
            )

            chunk_result: dict[str, Any]
            try:
                max_alloc = str(
                    int(
                        getattr(
                            settings,
                            "ffmpeg_max_alloc_bytes",
                            FFMPEG_DEFAULT_MAX_ALLOC_BYTES,
                        )
                    )
                )
                extraction = _run_command(
                    runner,
                    [
                        ffmpeg_bin,
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-max_alloc",
                        max_alloc,
                        "-y",
                        "-protocol_whitelist",
                        "file",
                        "-format_whitelist",
                        FFMPEG_INPUT_FORMATS,
                        "-ss",
                        _timestamp_argument(chunk.start_seconds),
                        "-i",
                        str(source),
                        "-t",
                        _timestamp_argument(chunk.duration_seconds),
                        "-map",
                        f"0:a:{audio_stream}",
                        "-vn",
                        "-sn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    timeout_seconds=chunk_timeout,
                    cancel_check=cancel_check,
                )
                if extraction.cancelled:
                    raise TranscriptionCancelled("Transcription cancelled")
                if extraction.timed_out:
                    raise RuntimeError("FFmpeg audio extraction timed out")
                if not extraction.ok or not wav_path.is_file():
                    raise RuntimeError(extraction.stderr or "FFmpeg audio extraction failed")
                frame_count = _wav_frame_count(wav_path)
                if _cancel_requested(cancel_check):
                    raise TranscriptionCancelled("Transcription cancelled")

                if frame_count == 0:
                    backend_result: dict[str, Any] = {
                        "detected_language": None,
                        "text": "",
                        "segments": [],
                    }
                    absolute_segments: list[dict[str, Any]] = []
                else:
                    _emit_progress(
                        progress,
                        stage="transcribing_chunk",
                        processed_chunks=processed_chunks,
                        total_chunks=len(chunks),
                        completed_chunks=completed_chunks,
                        failed_chunks=len(errors),
                        chunk=chunk,
                    )
                    backend_result = backend.transcribe(wav_path, language=language)
                    if _cancel_requested(cancel_check):
                        raise TranscriptionCancelled("Transcription cancelled")
                    absolute_segments = _absolute_segments(backend_result, chunk)
                chunk_result = {
                    "schema_version": 1,
                    "status": "completed",
                    "configuration_key": configuration_key,
                    "source": str(source),
                    "chunk": chunk.as_dict(),
                    "timestamps_absolute": True,
                    "backend": backend.name,
                    "model": backend.model_name,
                    "language_requested": language,
                    "detected_language": backend_result.get("detected_language"),
                    "segments": absolute_segments,
                }
                for metric in ("duration_seconds", "peak_rss_bytes"):
                    value = getattr(extraction, metric, None)
                    if value is not None:
                        chunk_result[f"extraction_{metric}"] = value
                _atomic_write_json(chunk_path, chunk_result)
                chunk_results.append(chunk_result)
                completed_chunks += 1
                processed_chunks += 1
                detected = chunk_result.get("detected_language")
                if detected and str(detected) not in detected_languages:
                    detected_languages.append(str(detected))
                chunk_summaries.append(
                    {
                        **chunk.as_dict(),
                        "status": "completed",
                        "segment_count": len(absolute_segments),
                        "cache_file": chunk_name,
                    }
                )
                _emit_progress(
                    progress,
                    stage="chunk_completed",
                    processed_chunks=processed_chunks,
                    total_chunks=len(chunks),
                    completed_chunks=completed_chunks,
                    failed_chunks=len(errors),
                    chunk=chunk,
                )
            except Exception as error:
                if _is_cancellation_exception(error) or _cancel_requested(cancel_check):
                    cancellation_error = error
                    break
                message = _bounded_error(error)
                chunk_result = {
                    "schema_version": 1,
                    "status": "error",
                    "configuration_key": configuration_key,
                    "source": str(source),
                    "chunk": chunk.as_dict(),
                    "timestamps_absolute": True,
                    "backend": backend.name,
                    "model": backend.model_name,
                    "language_requested": language,
                    "segments": [],
                    "error": message,
                    "error_type": type(error).__name__,
                }
                _atomic_write_json(chunk_path, chunk_result)
                chunk_results.append(chunk_result)
                processed_chunks += 1
                errors.append(
                    {
                        "chunk_index": chunk.index,
                        "start_seconds": chunk.start_seconds,
                        "end_seconds": chunk.end_seconds,
                        "error": message,
                        "error_type": type(error).__name__,
                    }
                )
                chunk_summaries.append(
                    {
                        **chunk.as_dict(),
                        "status": "error",
                        "segment_count": 0,
                        "cache_file": chunk_name,
                        "error": message,
                    }
                )
                _emit_progress(
                    progress,
                    stage="chunk_failed",
                    processed_chunks=processed_chunks,
                    total_chunks=len(chunks),
                    completed_chunks=completed_chunks,
                    failed_chunks=len(errors),
                    chunk=chunk,
                    detail=message,
                )
            finally:
                try:
                    wav_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove temporary WAV %s", wav_path)

        merged_segments = merge_chunk_segments(chunk_results)
        if cancellation_error is not None:
            status = "cancelled"
        elif errors and completed_chunks:
            status = "partial"
        elif errors:
            status = "failed"
        else:
            status = "completed"

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "status": status,
            "source": str(source),
            "fingerprint": paths.fingerprint,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "configuration_key": configuration_key,
            "backend": backend.name,
            "model": backend.model_name,
            "language_requested": language,
            "detected_languages": detected_languages,
            "start_seconds": requested_start,
            "end_seconds": requested_end,
            "chunk_seconds": chunk_seconds,
            "overlap_seconds": overlap_seconds,
            "total_chunks": len(chunks),
            "completed_chunks": completed_chunks,
            "processed_chunks": processed_chunks,
            "failed_chunks": len(errors),
            "chunks": chunk_summaries,
            "errors": errors,
            "segments": merged_segments,
            "text": " ".join(segment["text"] for segment in merged_segments).strip(),
        }
        _atomic_write_json(paths.manifest_path, manifest)
        _emit_progress(
            progress,
            stage=status,
            processed_chunks=processed_chunks,
            total_chunks=len(chunks),
            completed_chunks=completed_chunks,
            failed_chunks=len(errors),
        )

        if cancellation_error is not None:
            raise TranscriptionCancelled("Transcription cancelled") from cancellation_error
        return manifest
    finally:
        try:
            run_temp_dir.rmdir()
        except OSError:
            # Only remove the exact run directory when empty.  Any unexpected
            # artifact is retained for diagnosis inside the project cache.
            pass


__all__ = [
    "FasterWhisperBackend",
    "OpenAIWhisperBackend",
    "TranscriptionCancelled",
    "TranscriptionChunk",
    "build_chunks",
    "create_backend",
    "merge_chunk_segments",
    "transcribe_chunks",
]

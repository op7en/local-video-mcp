"""Validated, non-secret configuration for Local Video MCP.

Only the explicitly listed environment variables are read.  In particular,
this module never enumerates the environment or accesses credentials.  Cache
paths are constrained to the project directory to preserve the project's
local-only artifact boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from os import environ
from pathlib import Path
from typing import Mapping

from .security import FFMPEG_DEFAULT_MAX_ALLOC_BYTES, parse_allowed_roots

ALLOWED_SETTINGS_ENV_NAMES: tuple[str, ...] = (
    "VIDEO_MCP_CACHE_DIR",
    "VIDEO_MCP_ALLOWED_ROOTS",
    "VIDEO_MCP_FFMPEG_BIN",
    "FFMPEG_BIN",
    "VIDEO_MCP_FFPROBE_BIN",
    "FFPROBE_BIN",
    "VIDEO_MCP_FFMPEG_MAX_ALLOC_BYTES",
    "WHISPER_BACKEND",
    "VIDEO_MCP_WHISPER_BACKEND",
    "WHISPER_MODEL",
    "VIDEO_MCP_WHISPER_MODEL",
    "TRANSCRIPTION_CHUNK_SECONDS",
    "VIDEO_MCP_TRANSCRIPTION_CHUNK_SECONDS",
    "TRANSCRIPTION_OVERLAP_SECONDS",
    "VIDEO_MCP_TRANSCRIPTION_OVERLAP_SECONDS",
    "SCENE_SAMPLE_COUNT",
    "VIDEO_MCP_SCENE_SAMPLE_COUNT",
    "SCENE_DETECTION_ENABLED",
    "VIDEO_MCP_SCENE_DETECTION_ENABLED",
    "SCENE_THRESHOLD",
    "VIDEO_MCP_SCENE_THRESHOLD",
    "AUDIO_SILENCE_THRESHOLD_DB",
    "VIDEO_MCP_AUDIO_SILENCE_THRESHOLD_DB",
    "AUDIO_SILENCE_MIN_SECONDS",
    "VIDEO_MCP_AUDIO_SILENCE_MIN_SECONDS",
    "AUDIO_ACTIVITY_WINDOW_SECONDS",
    "VIDEO_MCP_AUDIO_ACTIVITY_WINDOW_SECONDS",
    "FFPROBE_TIMEOUT_SECONDS",
    "VIDEO_MCP_FFPROBE_TIMEOUT_SECONDS",
    "FFMPEG_TIMEOUT_SECONDS",
    "VIDEO_MCP_FFMPEG_TIMEOUT_SECONDS",
    "FRAME_TIMEOUT_SECONDS",
    "VIDEO_MCP_FRAME_TIMEOUT_SECONDS",
    "TRANSCRIPTION_CHUNK_TIMEOUT_SECONDS",
    "VIDEO_MCP_TRANSCRIPTION_CHUNK_TIMEOUT_SECONDS",
    "JOB_CANCEL_GRACE_SECONDS",
    "VIDEO_MCP_JOB_CANCEL_GRACE_SECONDS",
    "MAX_INDEX_WORKERS",
    "VIDEO_MCP_MAX_INDEX_WORKERS",
    "THUMBNAIL_WIDTH",
    "VIDEO_MCP_THUMBNAIL_WIDTH",
    "VIDEO_MCP_POWER_POLICY",
    "POWER_POLICY",
    "VIDEO_MCP_CPU_THREADS",
    "CPU_THREADS",
    "VIDEO_MCP_MIN_FREE_RAM_MB",
    "VIDEO_MCP_MIN_FREE_DISK_MB",
    "VIDEO_MCP_MAX_SUBPROCESS_OUTPUT_BYTES",
    "VIDEO_MCP_MAX_CACHE_SIZE_MB",
    "VIDEO_MCP_OFFLINE",
    "WHISPER_VAD_FILTER",
    "VIDEO_MCP_WHISPER_VAD_FILTER",
    "WHISPER_WORD_TIMESTAMPS",
    "VIDEO_MCP_WHISPER_WORD_TIMESTAMPS",
    "VIDEO_MCP_DEEPFILTER_BIN",
    "DEEPFILTER_BIN",
)


def _first_value(
    values: Mapping[str, str],
    names: tuple[str, ...],
    default: str,
) -> str:
    """Return the first non-empty value from a fixed allow-list of names."""

    for name in names:
        value = values.get(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _parse_float(
    values: Mapping[str, str],
    names: tuple[str, ...],
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = _first_value(values, names, str(default))
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{names[0]} must be a number") from error
    if not math.isfinite(value):
        raise ValueError(f"{names[0]} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{names[0]} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{names[0]} must be <= {maximum}")
    return value


def _parse_int(
    values: Mapping[str, str],
    names: tuple[str, ...],
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = _first_value(values, names, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{names[0]} must be an integer") from error
    if minimum is not None and value < minimum:
        raise ValueError(f"{names[0]} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{names[0]} must be <= {maximum}")
    return value


def _parse_bool(
    values: Mapping[str, str],
    names: tuple[str, ...],
    default: bool,
) -> bool:
    raw = _first_value(values, names, "true" if default else "false").casefold()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{names[0]} must be true or false")


def _project_child(project_root: Path, value: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    candidate = candidate.resolve(strict=False)
    if not candidate.is_relative_to(project_root):
        raise ValueError("VIDEO_MCP_CACHE_DIR must remain inside the project directory")
    return candidate


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings shared by the MCP server and background workers.

    Durations are expressed in seconds.  Job progress elsewhere in the project
    is expressed as a percentage from 0 through 100.
    """

    project_root: Path
    cache_dir: Path
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    whisper_backend: str = "openai-whisper"
    whisper_model: str = "base"
    transcription_chunk_seconds: float = 180.0
    transcription_overlap_seconds: float = 5.0
    scene_sample_count: int = 48
    scene_detection_enabled: bool = True
    scene_threshold: float = 0.35
    audio_silence_threshold_db: float = -35.0
    audio_silence_min_seconds: float = 0.6
    audio_activity_window_seconds: float = 5.0
    ffprobe_timeout_seconds: float = 30.0
    ffmpeg_timeout_seconds: float = 300.0
    frame_timeout_seconds: float = 90.0
    transcription_chunk_timeout_seconds: float = 1800.0
    job_cancel_grace_seconds: float = 10.0
    max_index_workers: int = 1
    thumbnail_width: int = 480
    allowed_source_roots: tuple[Path, ...] = ()
    require_allowed_roots: bool = False
    ffmpeg_max_alloc_bytes: int = FFMPEG_DEFAULT_MAX_ALLOC_BYTES
    power_policy: str = "auto"
    cpu_threads: int = 0
    min_free_ram_mb: int = 512
    min_free_disk_mb: int = 512
    max_subprocess_output_bytes: int = 8 * 1024 * 1024
    max_cache_size_mb: int = 4096
    offline: bool = False
    whisper_vad_filter: bool = True
    whisper_word_timestamps: bool = False
    deepfilter_bin: str = ""

    @classmethod
    def from_env(
        cls,
        project_root: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Settings:
        """Build settings from a fixed allow-list of non-secret variables."""

        root = (
            Path(project_root).resolve(strict=False)
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )
        values = environ if env is None else env
        cache_value = _first_value(
            values,
            ("VIDEO_MCP_CACHE_DIR",),
            ".analysis-cache",
        )
        cache_dir = _project_child(root, cache_value)

        backend = _first_value(
            values,
            ("WHISPER_BACKEND", "VIDEO_MCP_WHISPER_BACKEND"),
            "openai-whisper",
        ).casefold().replace("_", "-")
        backend_aliases = {
            "openai": "openai-whisper",
            "whisper": "openai-whisper",
            "faster": "faster-whisper",
        }
        backend = backend_aliases.get(backend, backend)
        if backend not in {"openai-whisper", "faster-whisper", "auto"}:
            raise ValueError(
                "WHISPER_BACKEND must be openai-whisper, faster-whisper, or auto"
            )

        chunk_seconds = _parse_float(
            values,
            ("TRANSCRIPTION_CHUNK_SECONDS", "VIDEO_MCP_TRANSCRIPTION_CHUNK_SECONDS"),
            180.0,
            minimum=30.0,
            maximum=900.0,
        )
        overlap_seconds = _parse_float(
            values,
            (
                "TRANSCRIPTION_OVERLAP_SECONDS",
                "VIDEO_MCP_TRANSCRIPTION_OVERLAP_SECONDS",
            ),
            5.0,
            minimum=0.0,
            maximum=60.0,
        )
        if overlap_seconds * 2 >= chunk_seconds:
            raise ValueError(
                "TRANSCRIPTION_OVERLAP_SECONDS must be less than half the chunk size"
            )

        power_policy = _first_value(
            values,
            ("VIDEO_MCP_POWER_POLICY", "POWER_POLICY"),
            "auto",
        ).casefold()
        if power_policy not in {"auto", "performance", "eco"}:
            raise ValueError(
                "VIDEO_MCP_POWER_POLICY must be auto, performance, or eco"
            )

        return cls(
            project_root=root,
            cache_dir=cache_dir,
            ffmpeg_bin=_first_value(
                values,
                ("VIDEO_MCP_FFMPEG_BIN", "FFMPEG_BIN"),
                "ffmpeg",
            ),
            ffprobe_bin=_first_value(
                values,
                ("VIDEO_MCP_FFPROBE_BIN", "FFPROBE_BIN"),
                "ffprobe",
            ),
            whisper_backend=backend,
            whisper_model=_first_value(
                values,
                ("WHISPER_MODEL", "VIDEO_MCP_WHISPER_MODEL"),
                "base",
            ),
            transcription_chunk_seconds=chunk_seconds,
            transcription_overlap_seconds=overlap_seconds,
            scene_sample_count=_parse_int(
                values,
                ("SCENE_SAMPLE_COUNT", "VIDEO_MCP_SCENE_SAMPLE_COUNT"),
                48,
                minimum=2,
                maximum=240,
            ),
            scene_detection_enabled=_parse_bool(
                values,
                ("SCENE_DETECTION_ENABLED", "VIDEO_MCP_SCENE_DETECTION_ENABLED"),
                True,
            ),
            scene_threshold=_parse_float(
                values,
                ("SCENE_THRESHOLD", "VIDEO_MCP_SCENE_THRESHOLD"),
                0.35,
                minimum=0.0,
                maximum=1.0,
            ),
            audio_silence_threshold_db=_parse_float(
                values,
                (
                    "AUDIO_SILENCE_THRESHOLD_DB",
                    "VIDEO_MCP_AUDIO_SILENCE_THRESHOLD_DB",
                ),
                -35.0,
                minimum=-100.0,
                maximum=-1.0,
            ),
            audio_silence_min_seconds=_parse_float(
                values,
                (
                    "AUDIO_SILENCE_MIN_SECONDS",
                    "VIDEO_MCP_AUDIO_SILENCE_MIN_SECONDS",
                ),
                0.6,
                minimum=0.05,
                maximum=60.0,
            ),
            audio_activity_window_seconds=_parse_float(
                values,
                (
                    "AUDIO_ACTIVITY_WINDOW_SECONDS",
                    "VIDEO_MCP_AUDIO_ACTIVITY_WINDOW_SECONDS",
                ),
                5.0,
                minimum=0.25,
                maximum=60.0,
            ),
            ffprobe_timeout_seconds=_parse_float(
                values,
                ("FFPROBE_TIMEOUT_SECONDS", "VIDEO_MCP_FFPROBE_TIMEOUT_SECONDS"),
                30.0,
                minimum=1.0,
            ),
            ffmpeg_timeout_seconds=_parse_float(
                values,
                ("FFMPEG_TIMEOUT_SECONDS", "VIDEO_MCP_FFMPEG_TIMEOUT_SECONDS"),
                300.0,
                minimum=1.0,
            ),
            frame_timeout_seconds=_parse_float(
                values,
                ("FRAME_TIMEOUT_SECONDS", "VIDEO_MCP_FRAME_TIMEOUT_SECONDS"),
                90.0,
                minimum=1.0,
            ),
            transcription_chunk_timeout_seconds=_parse_float(
                values,
                (
                    "TRANSCRIPTION_CHUNK_TIMEOUT_SECONDS",
                    "VIDEO_MCP_TRANSCRIPTION_CHUNK_TIMEOUT_SECONDS",
                ),
                1800.0,
                minimum=10.0,
            ),
            job_cancel_grace_seconds=_parse_float(
                values,
                (
                    "JOB_CANCEL_GRACE_SECONDS",
                    "VIDEO_MCP_JOB_CANCEL_GRACE_SECONDS",
                ),
                10.0,
                minimum=0.1,
                maximum=120.0,
            ),
            max_index_workers=_parse_int(
                values,
                ("MAX_INDEX_WORKERS", "VIDEO_MCP_MAX_INDEX_WORKERS"),
                1,
                minimum=1,
                maximum=8,
            ),
            thumbnail_width=_parse_int(
                values,
                ("THUMBNAIL_WIDTH", "VIDEO_MCP_THUMBNAIL_WIDTH"),
                480,
                minimum=64,
                maximum=3840,
            ),
            allowed_source_roots=parse_allowed_roots(
                _first_value(values, ("VIDEO_MCP_ALLOWED_ROOTS",), "")
            ),
            require_allowed_roots=True,
            ffmpeg_max_alloc_bytes=_parse_int(
                values,
                ("VIDEO_MCP_FFMPEG_MAX_ALLOC_BYTES",),
                FFMPEG_DEFAULT_MAX_ALLOC_BYTES,
                minimum=16 * 1024 * 1024,
                maximum=2 * 1024 * 1024 * 1024,
            ),
            power_policy=power_policy,
            cpu_threads=_parse_int(
                values,
                ("VIDEO_MCP_CPU_THREADS", "CPU_THREADS"),
                0,
                minimum=0,
                maximum=32,
            ),
            min_free_ram_mb=_parse_int(
                values,
                ("VIDEO_MCP_MIN_FREE_RAM_MB",),
                512,
                minimum=64,
                maximum=16384,
            ),
            min_free_disk_mb=_parse_int(
                values,
                ("VIDEO_MCP_MIN_FREE_DISK_MB",),
                512,
                minimum=64,
                maximum=102400,
            ),
            max_subprocess_output_bytes=_parse_int(
                values,
                ("VIDEO_MCP_MAX_SUBPROCESS_OUTPUT_BYTES",),
                8 * 1024 * 1024,
                minimum=65536,
                maximum=134217728,
            ),
            max_cache_size_mb=_parse_int(
                values,
                ("VIDEO_MCP_MAX_CACHE_SIZE_MB",),
                4096,
                minimum=0,
                maximum=524288,
            ),
            offline=_parse_bool(
                values,
                ("VIDEO_MCP_OFFLINE",),
                False,
            ),
            whisper_vad_filter=_parse_bool(
                values,
                ("WHISPER_VAD_FILTER", "VIDEO_MCP_WHISPER_VAD_FILTER"),
                True,
            ),
            whisper_word_timestamps=_parse_bool(
                values,
                ("WHISPER_WORD_TIMESTAMPS", "VIDEO_MCP_WHISPER_WORD_TIMESTAMPS"),
                False,
            ),
            deepfilter_bin=_first_value(
                values,
                ("VIDEO_MCP_DEEPFILTER_BIN", "DEEPFILTER_BIN"),
                "",
            ),
        )

    @property
    def resolved_whisper_backend(self) -> str:
        """Resolve 'auto' to the canonical installed Whisper backend name."""

        if self.whisper_backend == "auto":
            return (
                "faster-whisper"
                if importlib.util.find_spec("faster_whisper") is not None
                else "openai-whisper"
            )
        return self.whisper_backend

    @property
    def whisper_model_dir(self) -> Path:
        """Project-local directory for model weights and backend caches."""

        return self.cache_dir / "models" / self.resolved_whisper_backend

    @property
    def database_path(self) -> Path:
        """Location of the persistent job database."""

        return self.cache_dir / "jobs.sqlite3"

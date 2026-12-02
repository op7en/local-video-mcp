from __future__ import annotations

from collections.abc import Callable, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import uuid
from typing import Any, Protocol

from PIL import Image, ImageDraw, ImageFont

from .security import FFMPEG_INPUT_FORMATS
from .cache import CacheLayout, atomic_write_json, read_json, replace_file
from .config import Settings
from .security import FFMPEG_DEFAULT_MAX_ALLOC_BYTES, validate_source_path
from .subprocesses import CancelCallback, CommandResult, SubprocessRunner


class Runner(Protocol):
    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        timeout_seconds: float | None = None,
        cancel_requested: CancelCallback | None = None,
    ) -> CommandResult: ...


RunnerFactory = Callable[[], Runner]


class MediaError(RuntimeError):
    pass


class MediaCommandError(MediaError):
    pass


class MediaCancelledError(MediaError):
    pass


class MediaTimeoutError(MediaError):
    pass


class ContactSheetLimitError(ValueError):
    """Raised before extraction when a sheet would exceed memory safeguards."""

    def __init__(self, details: dict[str, Any]) -> None:
        self.details = details
        super().__init__(
            "contact_sheet_too_large: "
            + json.dumps(details, ensure_ascii=False, sort_keys=True)
        )


MAX_CONTACT_SHEET_PIXELS = 32_000_000
MAX_CONTACT_SHEET_WORKING_BYTES = 192 * 1024 * 1024
MAX_CONTACT_SHEET_DIMENSION = 65_000


_SILENCE_START_RE = re.compile(r"silence_start:\s*([-+0-9.eE]+)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([-+0-9.eE]+)(?:\s*\|\s*silence_duration:\s*([-+0-9.eE]+))?"
)
_MEAN_VOLUME_RE = re.compile(r"mean_volume:\s*([-+0-9.eE]+|-?inf)\s*dB", re.I)
_MAX_VOLUME_RE = re.compile(r"max_volume:\s*([-+0-9.eE]+|-?inf)\s*dB", re.I)
_ACTIVITY_FRAME_RE = re.compile(
    r"frame:\s*\d+\s+pts:\s*\S+\s+pts_time:\s*([-+0-9.eE]+)"
)
_ACTIVITY_RMS_RE = re.compile(
    r"lavfi\.astats\.Overall\.RMS_level=([-+0-9.eE]+|-?inf)", re.I
)


class MediaAnalyzer:
    """Bounded, cache-backed FFmpeg media operations.

    Every generated artifact is rooted in the CacheLayout entry associated with
    the source fingerprint.  Source media is only ever passed to ffprobe/ffmpeg
    as an input path.
    """

    def __init__(
        self,
        settings: Settings,
        layout: CacheLayout,
        runner_factory: RunnerFactory | Runner | None = None,
    ) -> None:
        self.settings = settings
        self.layout = layout
        self._runner_factory: RunnerFactory | Runner = (
            runner_factory if runner_factory is not None else (lambda: SubprocessRunner())
        )

    def _runner(self) -> Runner:
        if isinstance(self._runner_factory, type):
            return self._runner_factory()  # type: ignore[call-arg,return-value]
        if hasattr(self._runner_factory, "run"):
            return self._runner_factory  # type: ignore[return-value]
        return self._runner_factory()  # type: ignore[operator]

    def _source(self, path: str | os.PathLike[str]) -> Path:
        return validate_source_path(
            path,
            allowed_roots=self.settings.allowed_source_roots,
            require_allowed_roots=self.settings.require_allowed_roots,
            must_be_file=True,
        )

    def _max_alloc_str(self) -> str:
        return str(
            int(
                getattr(
                    self.settings,
                    "ffmpeg_max_alloc_bytes",
                    FFMPEG_DEFAULT_MAX_ALLOC_BYTES,
                )
            )
        )

    def probe(
        self,
        path: str | os.PathLike[str],
        *,
        cancel_requested: CancelCallback | None = None,
    ) -> dict[str, Any]:
        source = self._source(path)
        result = self._runner().run(
            [
                self.settings.ffprobe_bin,
                "-v",
                "error",
                "-max_alloc",
                self._max_alloc_str(),
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FFMPEG_INPUT_FORMATS,
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(source),
            ],
            timeout_seconds=self.settings.ffprobe_timeout_seconds,
            cancel_requested=cancel_requested,
        )
        self._require_success(result, "ffprobe")
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise MediaCommandError(f"ffprobe returned invalid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise MediaCommandError("ffprobe returned a non-object JSON result")
        return payload

    def get_video_info(
        self,
        path: str | os.PathLike[str],
        *,
        force: bool = False,
        cancel_requested: CancelCallback | None = None,
    ) -> dict[str, Any]:
        source = self._source(path)
        fingerprint, entry = self.layout.for_source(source)
        metadata_path = Path(entry.metadata_path)
        if not force:
            cached = _safe_read_json(metadata_path)
            if cached is not None and _metadata_cache_matches(
                cached,
                fingerprint=_fingerprint_key(fingerprint),
                source=source,
            ):
                cached["cache_hit"] = True
                return cached

        payload = self.probe(source, cancel_requested=cancel_requested)
        streams = payload.get("streams", [])
        video_stream = next(
            (
                stream
                for stream in streams
                if isinstance(stream, dict) and stream.get("codec_type") == "video"
            ),
            None,
        )
        audio_streams_raw = [
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "audio"
        ]
        audio_stream = audio_streams_raw[0] if audio_streams_raw else None
        if video_stream is None:
            raise MediaCommandError("Video stream not found")

        format_data = payload.get("format", {})
        if not isinstance(format_data, dict):
            format_data = {}
        container_duration = _first_float(format_data.get("duration"))
        video_duration = _first_float(video_stream.get("duration"))
        audio_duration = (
            _first_float(audio_stream.get("duration")) if audio_stream else None
        )
        duration = _first_float(container_duration, video_duration, audio_duration)
        avg_fps = _parse_fraction(video_stream.get("avg_frame_rate"))
        r_fps = _parse_fraction(video_stream.get("r_frame_rate"))
        is_vfr = bool(
            avg_fps is not None
            and r_fps is not None
            and avg_fps > 0
            and abs(r_fps - avg_fps) / avg_fps > 0.01
        )
        audio_streams = [
            {
                "audio_index": audio_idx,
                "stream_index": _optional_int(stream.get("index")),
                "codec_name": stream.get("codec_name"),
                "channels": _optional_int(stream.get("channels")),
                "channel_layout": stream.get("channel_layout"),
                "sample_rate": _optional_int(stream.get("sample_rate")),
                "duration_seconds": (
                    round(stream_dur, 6)
                    if (stream_dur := _first_float(stream.get("duration"))) is not None
                    else None
                ),
                "language": (
                    stream.get("tags", {}).get("language")
                    if isinstance(stream.get("tags"), dict)
                    else None
                ),
                "title": (
                    stream.get("tags", {}).get("title")
                    if isinstance(stream.get("tags"), dict)
                    else None
                ),
            }
            for audio_idx, stream in enumerate(audio_streams_raw)
        ]
        stat = source.stat()
        metadata: dict[str, Any] = {
            "fingerprint": _fingerprint_key(fingerprint),
            "name": source.name,
            "path": str(source),
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / 1024 / 1024, 2),
            "mtime_ns": stat.st_mtime_ns,
            "duration_seconds": round(duration, 6) if duration is not None else None,
            "container_duration_seconds": (
                round(container_duration, 6) if container_duration is not None else None
            ),
            "video_duration_seconds": (
                round(video_duration, 6) if video_duration is not None else None
            ),
            "audio_duration_seconds": (
                round(audio_duration, 6) if audio_duration is not None else None
            ),
            "width": _optional_int(video_stream.get("width")),
            "height": _optional_int(video_stream.get("height")),
            "fps": avg_fps,
            "r_frame_rate": r_fps,
            "is_vfr": is_vfr,
            "video_codec": video_stream.get("codec_name"),
            "video_profile": video_stream.get("profile"),
            "pixel_format": video_stream.get("pix_fmt"),
            "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
            "audio_channels": _optional_int(audio_stream.get("channels"))
            if audio_stream
            else None,
            "audio_sample_rate": _optional_int(audio_stream.get("sample_rate"))
            if audio_stream
            else None,
            "has_audio": audio_stream is not None,
            "audio_streams": audio_streams,
            "cache_hit": False,
        }
        atomic_write_json(metadata_path, metadata)
        return metadata

    def info(
        self,
        path: str | os.PathLike[str],
        *,
        force: bool = False,
        cancel_requested: CancelCallback | None = None,
    ) -> dict[str, Any]:
        return self.get_video_info(
            path, force=force, cancel_requested=cancel_requested
        )

    def extract_frame(
        self,
        path: str | os.PathLike[str],
        timestamp_seconds: float,
        *,
        force: bool = False,
        width: int | None = None,
        cancel_requested: CancelCallback | None = None,
    ) -> Path:
        source = self._source(path)
        timestamp = _finite_nonnegative(timestamp_seconds, "timestamp_seconds")
        target_width = int(width or self.settings.thumbnail_width)
        if target_width < 32 or target_width > 4096:
            raise ValueError("width must be between 32 and 4096")

        _, entry = self.layout.for_source(source)
        thumbnails_dir = Path(entry.thumbnails_dir)
        temp_dir = Path(entry.temp_dir)
        thumbnails_dir.mkdir(parents=True, exist_ok=True)
        temp_dir.mkdir(parents=True, exist_ok=True)
        timestamp_us = round(timestamp * 1_000_000)
        output = self.layout.ensure_safe_path(
            thumbnails_dir / f"frame_{timestamp_us:016d}_{target_width}.jpg"
        )
        if not force and _is_nonempty_file(output):
            return output

        # Cache roots already include a 64-character source key.  Keep the
        # unpublished basename short for legacy Windows MAX_PATH setups.
        temporary = self.layout.ensure_safe_path(
            temp_dir / f"fr-{uuid.uuid4().hex[:12]}.jpg"
        )
        try:
            def _run_frame_seek(ts: float) -> CommandResult:
                return self._runner().run(
                    [
                        self.settings.ffmpeg_bin,
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-max_alloc",
                        self._max_alloc_str(),
                        "-y",
                        "-protocol_whitelist",
                        "file",
                        "-format_whitelist",
                        FFMPEG_INPUT_FORMATS,
                        "-ss",
                        _ffmpeg_number(ts),
                        "-i",
                        str(source),
                        "-map",
                        "0:v:0",
                        "-frames:v",
                        "1",
                        "-vf",
                        f"scale={target_width}:-2",
                        "-q:v",
                        "3",
                        str(temporary),
                    ],
                    timeout_seconds=self.settings.frame_timeout_seconds,
                    cancel_requested=cancel_requested,
                )

            result = _run_frame_seek(timestamp)
            self._require_success(result, "frame extraction")
            if not _is_nonempty_file(temporary) and timestamp > 0.25:
                # Near-EOF timestamps (e.g. slight container/video duration
                # rounding) can produce 0 frames on exact seek; step back once.
                result = _run_frame_seek(max(0.0, timestamp - 0.25))
                self._require_success(result, "frame extraction")
            if not _is_nonempty_file(temporary):
                raise MediaCommandError("FFmpeg produced no frame")
            replace_file(temporary, output)
            return output
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def get_video_frame(
        self,
        path: str | os.PathLike[str],
        timestamp_seconds: float,
        *,
        force: bool = False,
        cancel_requested: CancelCallback | None = None,
    ) -> Path:
        return self.extract_frame(
            path,
            timestamp_seconds,
            force=force,
            cancel_requested=cancel_requested,
        )

    def contact_sheet(
        self,
        path: str | os.PathLike[str],
        start_seconds: float = 0,
        end_seconds: float | None = None,
        frame_count: int = 12,
        columns: int = 4,
        force: bool = False,
        *,
        cancel_requested: CancelCallback | None = None,
    ) -> Path:
        source = self._source(path)
        info = self.get_video_info(source, cancel_requested=cancel_requested)
        duration = _video_duration(info)
        start, end = _validate_range(start_seconds, end_seconds, duration)
        if not isinstance(frame_count, int) or isinstance(frame_count, bool):
            raise ValueError("frame_count must be an integer")
        if frame_count < 1 or frame_count > 48:
            raise ValueError("frame_count must be between 1 and 48")
        if not isinstance(columns, int) or isinstance(columns, bool):
            raise ValueError("columns must be an integer")
        columns = max(1, min(columns, frame_count))

        tile_width = int(self.settings.thumbnail_width)
        if tile_width < 32 or tile_width > 4096:
            raise ValueError("thumbnail_width must be between 32 and 4096")
        source_width = _optional_int(info.get("width"))
        source_height = _optional_int(info.get("height"))
        if not source_width or not source_height or source_width < 1 or source_height < 1:
            raise ValueError("contact_sheet_dimensions_unavailable")
        scaled_height = math.ceil(source_height * tile_width / source_width)
        tile_height = max(2, scaled_height + (scaled_height % 2))
        swapped_height = math.ceil(source_width * tile_width / source_height)
        decoded_tile_height_estimate = max(
            tile_height,
            swapped_height + (swapped_height % 2),
        )
        label_height = 28
        padding = 6
        rows = math.ceil(frame_count / columns)
        sheet_width = columns * tile_width + (columns + 1) * padding
        sheet_height = (
            rows * (tile_height + label_height) + (rows + 1) * padding
        )
        sheet_pixels = sheet_width * sheet_height
        # The sheet remains resident while one decoded, converted and resized
        # tile is processed.  Budget three RGB tile buffers conservatively.
        estimated_working_bytes = (
            sheet_pixels * 3
            + tile_width * decoded_tile_height_estimate * 3 * 3
        )
        violations: list[str] = []
        if sheet_width > MAX_CONTACT_SHEET_DIMENSION:
            violations.append("sheet_width")
        if sheet_height > MAX_CONTACT_SHEET_DIMENSION:
            violations.append("sheet_height")
        if sheet_pixels > MAX_CONTACT_SHEET_PIXELS:
            violations.append("sheet_pixels")
        if estimated_working_bytes > MAX_CONTACT_SHEET_WORKING_BYTES:
            violations.append("estimated_working_bytes")
        if violations:
            raise ContactSheetLimitError(
                {
                    "code": "contact_sheet_too_large",
                    "violations": violations,
                    "frame_count": frame_count,
                    "columns": columns,
                    "rows": rows,
                    "tile_width": tile_width,
                    "tile_height": tile_height,
                    "decoded_tile_height_estimate": decoded_tile_height_estimate,
                    "sheet_width": sheet_width,
                    "sheet_height": sheet_height,
                    "sheet_pixels": sheet_pixels,
                    "estimated_working_bytes": estimated_working_bytes,
                    "max_sheet_pixels": MAX_CONTACT_SHEET_PIXELS,
                    "max_working_bytes": MAX_CONTACT_SHEET_WORKING_BYTES,
                    "max_dimension": MAX_CONTACT_SHEET_DIMENSION,
                }
            )

        _, entry = self.layout.for_source(source)
        sheets_dir = Path(entry.contact_sheets_dir)
        temp_dir = Path(entry.temp_dir)
        sheets_dir.mkdir(parents=True, exist_ok=True)
        temp_dir.mkdir(parents=True, exist_ok=True)
        cache_parameters = json.dumps(
            {
                "layout_version": 2,
                "start": round(start, 6),
                "end": round(end, 6),
                "count": frame_count,
                "columns": columns,
                "width": tile_width,
                "height": tile_height,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        cache_suffix = hashlib.sha256(cache_parameters).hexdigest()[:20]
        output = self.layout.ensure_safe_path(
            sheets_dir / f"contact_sheet_{cache_suffix}.jpg"
        )
        if not force and _is_nonempty_file(output):
            return output

        timestamps = _uniform_timestamps(start, end, frame_count)
        sheet = Image.new(
            "RGB",
            (sheet_width, sheet_height),
            color=(18, 18, 18),
        )
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        # Keep the cache-local basename short enough for legacy Windows
        # MAX_PATH configurations; the entry directory already contains a
        # 64-character fingerprint.  Each partial sheet keeps its unique name
        # so concurrent callers never overwrite or unlink each other's output.
        temporary = self.layout.ensure_safe_path(
            temp_dir / f"partial-{uuid.uuid4().hex[:16]}.jpg"
        )
        successful_frames = 0
        errors: list[str] = []
        result_path = output
        keep_temporary = False
        try:
            for index, timestamp in enumerate(timestamps):
                column = index % columns
                row = index // columns
                x = padding + column * (tile_width + padding)
                y = padding + row * (tile_height + label_height + padding)
                tile: Image.Image
                try:
                    frame_path = self.extract_frame(
                        source,
                        timestamp,
                        force=force,
                        cancel_requested=cancel_requested,
                    )
                    with Image.open(frame_path) as frame:
                        converted = frame.convert("RGB")
                        try:
                            tile = _fit_tile(converted, tile_width, tile_height)
                        finally:
                            converted.close()
                    successful_frames += 1
                except MediaCancelledError:
                    raise
                except Exception as error:
                    message = _short_error(error)
                    errors.append(message)
                    tile = Image.new(
                        "RGB", (tile_width, tile_height), (48, 26, 26)
                    )
                    placeholder_draw = ImageDraw.Draw(tile)
                    placeholder_draw.text(
                        (8, 8), "FRAME ERROR", fill=(255, 210, 210), font=font
                    )
                    placeholder_draw.text(
                        (8, 26), message[:72], fill=(230, 180, 180), font=font
                    )

                try:
                    sheet.paste(tile, (x, y))
                    draw.text(
                        (x + 4, y + tile_height + 7),
                        _format_timestamp(timestamp),
                        fill=(245, 245, 245),
                        font=font,
                    )
                finally:
                    tile.close()

            if successful_frames == 0:
                raise MediaCommandError(
                    "No contact-sheet frames could be extracted: "
                    + "; ".join(errors)
                )
            sheet.save(temporary, format="JPEG", quality=88, optimize=True)
            if errors:
                # A placeholder sheet is useful to the current caller, but it
                # must not become the deterministic cache artifact.  Leaving
                # the final path unpublished makes the next non-forced request
                # retry only the thumbnails that failed transiently.
                result_path = temporary
                keep_temporary = True
            else:
                replace_file(temporary, output)
        finally:
            sheet.close()
            if not keep_temporary:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return result_path

    def get_video_contact_sheet(
        self,
        path: str | os.PathLike[str],
        start_seconds: float = 0,
        end_seconds: float | None = None,
        frame_count: int = 12,
        columns: int = 4,
        force: bool = False,
        *,
        cancel_requested: CancelCallback | None = None,
    ) -> Path:
        return self.contact_sheet(
            path,
            start_seconds,
            end_seconds,
            frame_count,
            columns,
            force,
            cancel_requested=cancel_requested,
        )

    def build_scene_index(
        self,
        path: str | os.PathLike[str],
        *,
        force: bool = False,
        cancel_requested: CancelCallback | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        source = self._source(path)
        fingerprint, entry = self.layout.for_source(source)
        scene_path = Path(entry.scene_index_path)
        requested_count = max(2, min(int(self.settings.scene_sample_count), 240))
        threshold = max(0.0, min(float(self.settings.scene_threshold), 1.0))
        detection_enabled = bool(self.settings.scene_detection_enabled)
        sample_width = min(int(self.settings.thumbnail_width), 320)
        if not force:
            cached = _safe_read_json(scene_path)
            if cached is not None and _scene_cache_matches(
                cached,
                fingerprint=_fingerprint_key(fingerprint),
                requested_count=requested_count,
                threshold=threshold,
                detection_enabled=detection_enabled,
                sample_width=sample_width,
            ):
                cached["cache_hit"] = True
                return cached

        info = self.get_video_info(source, cancel_requested=cancel_requested)
        duration = _video_duration(info)
        timestamps = _uniform_timestamps(0.0, duration, requested_count)
        samples: list[dict[str, Any]] = []
        previous_pixels: tuple[int, ...] | None = None
        errors: list[dict[str, Any]] = []

        total_samples = len(timestamps)
        for sample_number, timestamp in enumerate(timestamps, start=1):
            sample: dict[str, Any] = {
                "timestamp_seconds": round(timestamp, 3),
                "difference_score": None,
                "scene_change": False,
            }
            try:
                thumbnail = self.extract_frame(
                    source,
                    timestamp,
                    force=force,
                    width=sample_width,
                    cancel_requested=cancel_requested,
                )
                pixels = _difference_pixels(thumbnail)
                score = (
                    None
                    if previous_pixels is None
                    else _mean_pixel_difference(previous_pixels, pixels)
                )
                sample["thumbnail_path"] = str(thumbnail)
                sample["difference_score"] = (
                    round(score, 6) if score is not None else None
                )
                sample["scene_change"] = bool(
                    detection_enabled
                    and score is not None
                    and score >= threshold
                )
                previous_pixels = pixels
            except MediaCancelledError:
                if progress is not None:
                    progress(sample_number, total_samples)
                raise
            except Exception as error:
                message = _short_error(error)
                sample["error"] = message
                errors.append(
                    {"timestamp_seconds": round(timestamp, 3), "error": message}
                )
            samples.append(sample)
            if progress is not None:
                progress(sample_number, total_samples)

        successful = [sample for sample in samples if "thumbnail_path" in sample]
        representative = _representative_timestamps(successful)
        scene_index: dict[str, Any] = {
            "fingerprint": _fingerprint_key(fingerprint),
            "path": str(source),
            "duration_seconds": round(duration, 6),
            "method": "bounded_uniform_fast_seek_pixel_difference",
            "scene_detection_enabled": detection_enabled,
            "scene_threshold": threshold,
            "thumbnail_width": sample_width,
            "sample_count_requested": requested_count,
            "sample_count_succeeded": len(successful),
            "samples": samples,
            "representative_timestamps": representative,
            "errors": errors,
            "cache_hit": False,
        }
        atomic_write_json(scene_path, scene_index)
        return scene_index

    def analyze_audio(
        self,
        path: str | os.PathLike[str],
        *,
        force: bool = False,
        audio_stream: int = 0,
        cancel_requested: CancelCallback | None = None,
    ) -> dict[str, Any]:
        if isinstance(audio_stream, bool) or not isinstance(audio_stream, int) or audio_stream < 0:
            raise ValueError("audio_stream must be a non-negative integer")
        source = self._source(path)
        fingerprint, entry = self.layout.for_source(source)
        audio_path = Path(entry.audio_activity_path)
        threshold_db = float(self.settings.audio_silence_threshold_db)
        minimum_silence = max(0.05, float(self.settings.audio_silence_min_seconds))
        window_seconds = max(0.25, float(self.settings.audio_activity_window_seconds))
        if not force:
            cached = _safe_read_json(audio_path)
            if cached is not None and _audio_cache_matches(
                cached,
                fingerprint=_fingerprint_key(fingerprint),
                threshold_db=threshold_db,
                minimum_silence=minimum_silence,
                window_seconds=window_seconds,
                audio_stream=audio_stream,
            ):
                cached["cache_hit"] = True
                return cached

        info = self.get_video_info(source, cancel_requested=cancel_requested)
        duration = _positive_duration(info)

        if not info.get("has_audio"):
            no_audio: dict[str, Any] = {
                "fingerprint": _fingerprint_key(fingerprint),
                "path": str(source),
                "duration_seconds": round(duration, 6),
                "has_audio": False,
                "status": "no_audio",
                "silence_intervals": [],
                "speech_intervals": [],
                "activity_windows": [],
                "loudness": {"mean_volume_db": None, "max_volume_db": None},
                "summary": {
                    "silence_seconds": 0.0,
                    "speech_seconds": 0.0,
                    "silence_ratio": None,
                    "mean_rms_db": None,
                    "peak_window_rms_db": None,
                    "active_window_count": 0,
                },
                "errors": [],
                "cache_hit": False,
            }
            atomic_write_json(audio_path, no_audio)
            return no_audio

        errors: list[str] = []
        silence_intervals: list[dict[str, float]] = []
        mean_volume: float | None = None
        max_volume: float | None = None
        silence_result = self._runner().run(
            [
                self.settings.ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-v",
                "info",
                "-max_alloc",
                self._max_alloc_str(),
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FFMPEG_INPUT_FORMATS,
                "-i",
                str(source),
                "-map",
                f"0:a:{audio_stream}",
                "-vn",
                "-sn",
                "-af",
                (
                    f"silencedetect=noise={_ffmpeg_number(threshold_db)}dB:"
                    f"d={_ffmpeg_number(minimum_silence)},volumedetect"
                ),
                "-f",
                "null",
                os.devnull,
            ],
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            cancel_requested=cancel_requested,
        )
        self._raise_if_interrupted(silence_result, "audio silence analysis")
        if silence_result.returncode == 0:
            silence_intervals = _parse_silence_intervals(
                silence_result.stderr, duration
            )
            mean_volume = _parse_decibels(_MEAN_VOLUME_RE, silence_result.stderr)
            max_volume = _parse_decibels(_MAX_VOLUME_RE, silence_result.stderr)
        else:
            errors.append(
                f"silencedetect/volumedetect failed: {_result_error(silence_result)}"
            )

        sample_count = max(1, round(window_seconds * 16_000))
        activity_result = self._runner().run(
            [
                self.settings.ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-v",
                "info",
                "-max_alloc",
                self._max_alloc_str(),
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FFMPEG_INPUT_FORMATS,
                "-i",
                str(source),
                "-map",
                f"0:a:{audio_stream}",
                "-vn",
                "-sn",
                "-af",
                (
                    "aresample=16000,"
                    f"asetnsamples=n={sample_count}:p=1,"
                    "astats=metadata=1:reset=1,"
                    "ametadata=print:key=lavfi.astats.Overall.RMS_level"
                ),
                "-f",
                "null",
                os.devnull,
            ],
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            cancel_requested=cancel_requested,
        )
        self._raise_if_interrupted(activity_result, "audio activity analysis")
        activity_windows: list[dict[str, Any]] = []
        if activity_result.returncode == 0:
            activity_windows = _parse_activity_windows(
                f"{activity_result.stdout}\n{activity_result.stderr}",
                duration,
                window_seconds,
                threshold_db,
            )
        else:
            errors.append(f"astats failed: {_result_error(activity_result)}")

        silence_analysis_ok = silence_result.returncode == 0
        speech_intervals = (
            _interval_complement(silence_intervals, duration)
            if silence_analysis_ok
            else []
        )
        silence_seconds = (
            sum(interval["duration_seconds"] for interval in silence_intervals)
            if silence_analysis_ok
            else None
        )
        speech_seconds = (
            sum(interval["duration_seconds"] for interval in speech_intervals)
            if silence_analysis_ok
            else None
        )
        rms_values = [
            window["rms_db"]
            for window in activity_windows
            if isinstance(window.get("rms_db"), (int, float))
        ]
        audio_analysis: dict[str, Any] = {
            "fingerprint": _fingerprint_key(fingerprint),
            "path": str(source),
            "duration_seconds": round(duration, 6),
            "has_audio": True,
            "audio_stream": audio_stream,
            "status": "complete" if not errors else "partial",
            "silence_threshold_db": threshold_db,
            "silence_minimum_seconds": minimum_silence,
            "activity_window_seconds": window_seconds,
            "silence_intervals": silence_intervals,
            "speech_intervals": speech_intervals,
            "activity_windows": activity_windows,
            "loudness": {
                "mean_volume_db": mean_volume,
                "max_volume_db": max_volume,
            },
            "summary": {
                "silence_seconds": round(silence_seconds, 3)
                if silence_seconds is not None
                else None,
                "speech_seconds": round(speech_seconds, 3)
                if speech_seconds is not None
                else None,
                "silence_ratio": round(silence_seconds / duration, 6)
                if silence_seconds is not None
                else None,
                "mean_rms_db": round(statistics.fmean(rms_values), 3)
                if rms_values
                else None,
                "peak_window_rms_db": round(max(rms_values), 3)
                if rms_values
                else None,
                "active_window_count": sum(
                    1 for window in activity_windows if window.get("is_active")
                ),
            },
            "errors": errors,
            "cache_hit": False,
        }
        atomic_write_json(audio_path, audio_analysis)
        return audio_analysis

    @staticmethod
    def _raise_if_interrupted(result: CommandResult, operation: str) -> None:
        if result.cancelled:
            raise MediaCancelledError(f"{operation} was cancelled")
        if result.timed_out:
            raise MediaTimeoutError(f"{operation} timed out")

    @classmethod
    def _require_success(cls, result: CommandResult, operation: str) -> None:
        cls._raise_if_interrupted(result, operation)
        if result.returncode != 0:
            raise MediaCommandError(f"{operation} failed: {_result_error(result)}")


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return dict(payload) if isinstance(payload, dict) else None


def _float_matches(value: Any, expected: float) -> bool:
    try:
        actual = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(actual) and math.isclose(
        actual,
        expected,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


def _metadata_cache_matches(
    cached: dict[str, Any],
    *,
    fingerprint: str,
    source: Path,
) -> bool:
    if str(cached.get("fingerprint", "")) != fingerprint:
        return False
    raw_path = cached.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return False
    try:
        if Path(raw_path).resolve(strict=False) != source:
            return False
    except (OSError, RuntimeError, ValueError):
        return False
    duration = _first_float(cached.get("duration_seconds"))
    return duration is not None and duration > 0


def _scene_cache_matches(
    cached: dict[str, Any],
    *,
    fingerprint: str,
    requested_count: int,
    threshold: float,
    detection_enabled: bool,
    sample_width: int,
) -> bool:
    if str(cached.get("fingerprint", "")) != fingerprint:
        return False
    errors = cached.get("errors", [])
    if not isinstance(errors, list) or errors:
        return False
    try:
        cached_count = int(cached.get("sample_count_requested"))
        cached_width = int(cached.get("thumbnail_width"))
    except (TypeError, ValueError, OverflowError):
        return False
    return (
        cached_count == requested_count
        and cached_width == sample_width
        and cached.get("scene_detection_enabled") is detection_enabled
        and _float_matches(cached.get("scene_threshold"), threshold)
    )


def _audio_cache_matches(
    cached: dict[str, Any],
    *,
    fingerprint: str,
    threshold_db: float,
    minimum_silence: float,
    window_seconds: float,
    audio_stream: int = 0,
) -> bool:
    if str(cached.get("fingerprint", "")) != fingerprint:
        return False
    errors = cached.get("errors", [])
    if not isinstance(errors, list) or errors:
        return False
    # Threshold/window settings do not affect the stable no-audio result.
    if cached.get("has_audio") is False and cached.get("status") == "no_audio":
        return True
    if cached.get("status") != "complete":
        return False
    cached_stream = cached.get("audio_stream", 0)
    if cached_stream != audio_stream:
        return False
    return (
        _float_matches(cached.get("silence_threshold_db"), threshold_db)
        and _float_matches(cached.get("silence_minimum_seconds"), minimum_silence)
        and _float_matches(cached.get("activity_window_seconds"), window_seconds)
    )


def _fingerprint_key(fingerprint: Any) -> str:
    cache_key = getattr(fingerprint, "cache_key", fingerprint)
    return str(cache_key)


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _first_float(*values: Any) -> float | None:
    for value in values:
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(parsed) and parsed >= 0:
            return parsed
    return None


def _parse_fraction(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        numerator, denominator = value.split("/", 1)
        denominator_number = float(denominator)
        if denominator_number == 0:
            return None
        result = float(numerator) / denominator_number
        return round(result, 6) if math.isfinite(result) else None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _finite_nonnegative(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return result


def _positive_duration(info: dict[str, Any]) -> float:
    duration = _first_float(info.get("duration_seconds"))
    if duration is None or duration <= 0:
        raise MediaError("Could not determine a positive video duration")
    return duration


def _video_duration(info: dict[str, Any]) -> float:
    """Prefer the video stream's duration so frame seeks never overshoot EOF."""

    video_dur = _first_float(info.get("video_duration_seconds"))
    if video_dur is not None and video_dur > 0:
        return video_dur
    return _positive_duration(info)


def _validate_range(
    start_seconds: float, end_seconds: float | None, duration: float
) -> tuple[float, float]:
    start = _finite_nonnegative(start_seconds, "start_seconds")
    end = duration if end_seconds is None else _finite_nonnegative(
        end_seconds, "end_seconds"
    )
    if start >= duration:
        raise ValueError("start_seconds must be before the end of the video")
    if end > duration + 1e-6:
        raise ValueError("end_seconds must not exceed the video duration")
    end = min(end, duration)
    if end <= start:
        raise ValueError("end_seconds must be greater than start_seconds")
    return start, end


def _uniform_timestamps(start: float, end: float, count: int) -> list[float]:
    span = end - start
    return [start + span * ((index + 0.5) / count) for index in range(count)]


def _ffmpeg_number(value: float) -> str:
    return format(float(value), ".6f")


def _format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _fit_tile(image: Image.Image, width: int, height: int) -> Image.Image:
    resized = image.copy()
    canvas: Image.Image | None = None
    try:
        resized.thumbnail((width, height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(
            resized,
            ((width - resized.width) // 2, (height - resized.height) // 2),
        )
        return canvas
    except Exception:
        if canvas is not None:
            canvas.close()
        raise
    finally:
        resized.close()


def _difference_pixels(path: Path) -> tuple[int, ...]:
    with Image.open(path) as image:
        reduced = image.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
        try:
            return tuple(reduced.get_flattened_data())
        finally:
            reduced.close()


def _mean_pixel_difference(
    previous: tuple[int, ...], current: tuple[int, ...]
) -> float:
    if len(previous) != len(current) or not previous:
        raise ValueError("Incompatible scene sample images")
    return sum(abs(left - right) for left, right in zip(previous, current)) / (
        len(previous) * 255.0
    )


def _representative_timestamps(samples: list[dict[str, Any]]) -> list[float]:
    if not samples:
        return []
    target_count = min(12, len(samples))
    chosen: set[int] = {0, len(samples) - 1}
    changes = sorted(
        range(1, len(samples)),
        key=lambda index: float(samples[index].get("difference_score") or 0.0),
        reverse=True,
    )
    for index in changes:
        if len(chosen) >= target_count:
            break
        if samples[index].get("scene_change"):
            chosen.add(index)
    if len(chosen) < target_count:
        for offset in range(target_count):
            index = round(offset * (len(samples) - 1) / max(1, target_count - 1))
            chosen.add(index)
            if len(chosen) >= target_count:
                break
    return [
        round(float(samples[index]["timestamp_seconds"]), 3)
        for index in sorted(chosen)
    ]


def _parse_silence_intervals(text: str, duration: float) -> list[dict[str, float]]:
    events: list[tuple[int, str, float]] = []
    for match in _SILENCE_START_RE.finditer(text):
        events.append((match.start(), "start", float(match.group(1))))
    for match in _SILENCE_END_RE.finditer(text):
        events.append((match.start(), "end", float(match.group(1))))
    events.sort(key=lambda event: event[0])

    intervals: list[tuple[float, float]] = []
    open_start: float | None = None
    for _, event_type, raw_value in events:
        value = max(0.0, min(duration, raw_value))
        if event_type == "start":
            if open_start is None:
                open_start = value
        elif open_start is not None:
            if value > open_start:
                intervals.append((open_start, value))
            open_start = None
        elif value > 0:
            intervals.append((0.0, value))
    if open_start is not None and duration > open_start:
        intervals.append((open_start, duration))
    merged = _merge_intervals(intervals)
    return [_interval_payload(start, end) for start, end in merged]


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1] + 1e-6:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _interval_complement(
    silence_intervals: list[dict[str, float]], duration: float
) -> list[dict[str, float]]:
    speech: list[dict[str, float]] = []
    cursor = 0.0
    for silence in silence_intervals:
        start = max(cursor, float(silence["start_seconds"]))
        end = min(duration, float(silence["end_seconds"]))
        if start > cursor:
            speech.append(_interval_payload(cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        speech.append(_interval_payload(cursor, duration))
    return speech


def _interval_payload(start: float, end: float) -> dict[str, float]:
    return {
        "start_seconds": round(start, 3),
        "end_seconds": round(end, 3),
        "duration_seconds": round(max(0.0, end - start), 3),
    }


def _parse_decibels(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    if match is None:
        return None
    return _decibel_value(match.group(1))


def _decibel_value(raw: str) -> float | None:
    if "inf" in raw.lower():
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _parse_activity_windows(
    text: str,
    duration: float,
    window_seconds: float,
    threshold_db: float,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    current_start: float | None = None
    for line in text.splitlines():
        frame_match = _ACTIVITY_FRAME_RE.search(line)
        if frame_match is not None:
            current_start = max(0.0, float(frame_match.group(1)))
            continue
        rms_match = _ACTIVITY_RMS_RE.search(line)
        if rms_match is None or current_start is None or current_start >= duration:
            continue
        rms_db = _decibel_value(rms_match.group(1))
        end = min(duration, current_start + window_seconds)
        activity = 0.0
        if rms_db is not None:
            denominator = max(1.0, 0.0 - threshold_db)
            activity = max(0.0, min(1.0, (rms_db - threshold_db) / denominator))
        windows.append(
            {
                "start_seconds": round(current_start, 3),
                "end_seconds": round(end, 3),
                "duration_seconds": round(end - current_start, 3),
                "rms_db": round(rms_db, 3) if rms_db is not None else None,
                "activity": round(activity, 6),
                "is_active": bool(rms_db is not None and rms_db > threshold_db),
            }
        )
        current_start = None
    return windows


def _result_error(result: CommandResult) -> str:
    message = result.stderr.strip() or result.stdout.strip()
    if not message:
        message = f"exit code {result.returncode}"
    return message[-2000:]


def _short_error(error: Exception) -> str:
    message = str(error).strip() or error.__class__.__name__
    return message[-500:]

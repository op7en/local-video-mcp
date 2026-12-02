"""Streaming Audio QA engine built on FFmpeg, FFprobe, and NumPy.

Analyses audio-only files and multi-track video containers in a single streaming
FFmpeg pass (O(1) memory for long recordings), followed by bounded pause-slice
FFT analysis for stationary 50/60 Hz mains hum and harmonics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import uuid

import numpy as np

from .security import FFMPEG_INPUT_FORMATS
from .cache import CacheEntryPaths, CacheLayout, SourceFingerprint, atomic_write_json, read_json
from .config import Settings
from .resources import detect_power_state
from .subprocesses import SubprocessRunner


SCHEMA_VERSION = 1

SUPPORTED_TARGET_PROFILES: dict[str, dict[str, float]] = {
    "voiceover": {
        "target_lufs": -16.0,
        "loudness_tolerance_lu": 2.0,
        "max_true_peak_dbtp": -1.5,
    },
    "youtube": {
        "target_lufs": -14.0,
        "loudness_tolerance_lu": 2.0,
        "max_true_peak_dbtp": -1.0,
    },
    "ebu_r128": {
        "target_lufs": -23.0,
        "loudness_tolerance_lu": 1.0,
        "max_true_peak_dbtp": -1.0,
    },
}

_FRAME_RE = re.compile(r"^frame:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([^\s]+)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([-+]?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([-+]?\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*([-+]?\d+(?:\.\d+)?)"
)
_SUMMARY_VALUE_RE = re.compile(r"^\s*([A-Za-z ]+):\s*([-+]?(?:\d+(?:\.\d+)?|inf|nan))", re.IGNORECASE)
_ASTATS_CH_RE = re.compile(r"^lavfi\.astats\.(\d+)\.(.+)$")

_HUM_SAMPLE_RATE = 8000
_HUM_MAX_SLICES = 3
_HUM_SLICE_SECONDS = 1.5
_HUM_MIN_SLICE_SECONDS = 0.75
_LOUDNESS_JUMP_THRESHOLD_DB = 8.0
_LONG_PAUSE_DEFAULT_SECONDS = 1.5


class AudioQAError(RuntimeError):
    """Raised when FFmpeg/FFprobe cannot inspect or decode the audio stream."""


class AudioQACancelledError(AudioQAError):
    """Raised when an Audio QA run is cancelled cooperatively."""


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _round_or_none(value: float | None, digits: int = 3) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def normalize_target_profile(profile: str | None) -> str:
    """Validate and normalize the target loudness profile name."""

    name = (profile or "voiceover").strip().lower().replace("-", "_")
    if name not in SUPPORTED_TARGET_PROFILES:
        allowed = ", ".join(sorted(SUPPORTED_TARGET_PROFILES))
        raise ValueError(f"Unsupported target_profile '{profile}'. Allowed: {allowed}")
    return name


def audio_qa_cache_path(entry: CacheEntryPaths, audio_stream: int = 0) -> Path:
    """Return the canonical cache artifact path for one audio stream."""

    stream_idx = int(audio_stream)
    if stream_idx < 0:
        raise ValueError("audio_stream must be >= 0")
    return entry.root / f"audio-qa-a{stream_idx}.json"


def _parse_ebur128_summary(stderr: str) -> dict[str, float | None]:
    """Parse the FFmpeg ebur128 Summary block from stderr."""

    summary: dict[str, float | None] = {
        "integrated_lufs": None,
        "integrated_threshold_lufs": None,
        "loudness_range_lu": None,
        "sample_peak_dbfs": None,
        "true_peak_dbtp": None,
    }
    in_summary = False
    section = ""
    for line in stderr.splitlines():
        if "Summary:" in line and "ebur128" in line:
            in_summary = True
            section = ""
            continue
        if not in_summary:
            continue
        stripped = line.strip()
        if stripped.startswith("[out#") or stripped.startswith("size="):
            break
        lower = stripped.lower()
        if lower.startswith("integrated loudness:"):
            section = "integrated"
            continue
        if lower.startswith("loudness range:"):
            section = "lra"
            continue
        if lower.startswith("sample peak:"):
            section = "sample_peak"
            continue
        if lower.startswith("true peak:"):
            section = "true_peak"
            continue
        match = _SUMMARY_VALUE_RE.match(line)
        if not match:
            continue
        key = match.group(1).strip().lower()
        val = _parse_finite_float(match.group(2))
        if section == "integrated":
            if key == "i":
                summary["integrated_lufs"] = val
            elif key == "threshold":
                summary["integrated_threshold_lufs"] = val
        elif section == "lra" and key == "lra":
            summary["loudness_range_lu"] = val
        elif section == "sample_peak" and key == "peak":
            summary["sample_peak_dbfs"] = val
        elif section == "true_peak" and key == "peak":
            summary["true_peak_dbtp"] = val
    return summary


def _parse_silencedetect_stderr(
    stderr: str,
    *,
    duration_seconds: float,
) -> list[dict[str, float]]:
    """Parse silencedetect intervals from FFmpeg stderr."""

    intervals: list[dict[str, float]] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        if "silencedetect" not in line:
            continue
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            val = _parse_finite_float(start_match.group(1))
            if val is not None:
                open_start = max(0.0, val)
            continue
        end_match = _SILENCE_END_RE.search(line)
        if end_match:
            end_val = _parse_finite_float(end_match.group(1))
            dur_val = _parse_finite_float(end_match.group(2))
            if end_val is None:
                continue
            start_val = (
                open_start
                if open_start is not None
                else max(0.0, end_val - (dur_val or 0.0))
            )
            open_start = None
            if end_val > start_val:
                intervals.append(
                    {
                        "start_seconds": round(start_val, 3),
                        "end_seconds": round(end_val, 3),
                        "duration_seconds": round(end_val - start_val, 3),
                    }
                )
    if open_start is not None and duration_seconds > open_start + 0.05:
        intervals.append(
            {
                "start_seconds": round(open_start, 3),
                "end_seconds": round(duration_seconds, 3),
                "duration_seconds": round(duration_seconds - open_start, 3),
            }
        )
    return intervals


def _stream_ebu_metadata(path: Path, *, duration_seconds: float) -> dict[str, float | None]:
    """Stream ebu.txt line-by-line to extract momentary and short-term LUFS extrema."""

    momentary_max: float | None = None
    short_term_max: float | None = None
    short_term_min: float | None = None
    fallback_short_term_max: float | None = None
    fallback_short_term_min: float | None = None

    current_pts_time = 0.0
    if not path.is_file():
        return {
            "momentary_max_lufs": None,
            "short_term_max_lufs": None,
            "short_term_min_lufs": None,
        }

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            frame_match = _FRAME_RE.match(line)
            if frame_match:
                pts_val = _parse_finite_float(frame_match.group(3))
                if pts_val is not None:
                    current_pts_time = pts_val
                continue
            if line.startswith("lavfi.r128.M="):
                val = _parse_finite_float(line.split("=", 1)[1])
                if val is not None and val > -100.0:
                    if momentary_max is None or val > momentary_max:
                        momentary_max = val
            elif line.startswith("lavfi.r128.S="):
                val = _parse_finite_float(line.split("=", 1)[1])
                if val is not None and val > -100.0:
                    if fallback_short_term_max is None or val > fallback_short_term_max:
                        fallback_short_term_max = val
                    if fallback_short_term_min is None or val < fallback_short_term_min:
                        fallback_short_term_min = val
                    # EBU R128 short-term window is 3.0s; exclude warmup < 2.9s when audio >= 3.0s.
                    if duration_seconds < 3.0 or current_pts_time >= 2.9:
                        if short_term_max is None or val > short_term_max:
                            short_term_max = val
                        if short_term_min is None or val < short_term_min:
                            short_term_min = val

    return {
        "momentary_max_lufs": _round_or_none(momentary_max, 2),
        "short_term_max_lufs": _round_or_none(
            short_term_max if short_term_max is not None else fallback_short_term_max,
            2,
        ),
        "short_term_min_lufs": _round_or_none(
            short_term_min if short_term_min is not None else fallback_short_term_min,
            2,
        ),
    }


def _stream_astats_metadata(
    path: Path,
    *,
    window_seconds: float,
    duration_seconds: float,
    channels: int,
) -> list[dict[str, Any]]:
    """Stream meta.txt line-by-line into bounded per-window acoustic summaries."""

    windows: list[dict[str, Any]] = []
    if not path.is_file():
        return windows

    current: dict[str, Any] | None = None

    def flush_current() -> None:
        nonlocal current
        if current is None:
            return
        start = float(current["start_seconds"])
        end = min(duration_seconds, start + window_seconds) if duration_seconds > 0 else start + window_seconds
        if end <= start:
            end = start + window_seconds
        ch_rms: dict[int, float] = current["ch_rms"]
        ch_imbalance: float | None = None
        if channels >= 2 and 1 in ch_rms and 2 in ch_rms:
            ch_imbalance = round(abs(ch_rms[1] - ch_rms[2]), 2)
        elif channels >= 2 and (1 in ch_rms) != (2 in ch_rms):
            # One channel has finite RMS and the other is digital silence (-inf).
            ch_imbalance = 96.0
        windows.append(
            {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "rms_db": _round_or_none(current["rms_db"], 2),
                "peak_db": _round_or_none(current["peak_db"], 2),
                "dc_offset": _round_or_none(current["dc_offset_abs"], 5),
                "flat_factor": _round_or_none(current["flat_factor_max"], 4),
                "phase_correlation": _round_or_none(current["phase"], 4),
                "channel_imbalance_db": ch_imbalance,
                "nan_count": int(current["nan_count"]),
                "inf_count": int(current["inf_count"]),
            }
        )
        current = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            frame_match = _FRAME_RE.match(line)
            if frame_match:
                flush_current()
                pts_time = _parse_finite_float(frame_match.group(3)) or 0.0
                current = {
                    "start_seconds": max(0.0, pts_time),
                    "rms_db": None,
                    "peak_db": None,
                    "dc_offset_abs": None,
                    "flat_factor_max": 0.0,
                    "phase": None,
                    "ch_rms": {},
                    "nan_count": 0,
                    "inf_count": 0,
                }
                continue
            if current is None or "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            if key == "lavfi.aphasemeter.phase":
                val = _parse_finite_float(raw_val)
                if val is not None:
                    current["phase"] = max(-1.0, min(1.0, val))
                continue
            if key == "lavfi.astats.Overall.RMS_level":
                current["rms_db"] = _parse_finite_float(raw_val)
                continue
            if key == "lavfi.astats.Overall.Peak_level":
                current["peak_db"] = _parse_finite_float(raw_val)
                continue
            if key == "lavfi.astats.Overall.DC_offset":
                val = _parse_finite_float(raw_val)
                if val is not None:
                    abs_val = abs(val)
                    prev = current["dc_offset_abs"]
                    current["dc_offset_abs"] = abs_val if prev is None else max(prev, abs_val)
                continue
            if key == "lavfi.astats.Overall.Flat_factor":
                val = _parse_finite_float(raw_val)
                if val is not None:
                    current["flat_factor_max"] = max(float(current["flat_factor_max"]), val)
                continue
            ch_match = _ASTATS_CH_RE.match(key)
            if ch_match:
                ch_idx = int(ch_match.group(1))
                metric = ch_match.group(2)
                if metric == "RMS_level":
                    val = _parse_finite_float(raw_val)
                    if val is not None:
                        current["ch_rms"][ch_idx] = val
                elif metric == "DC_offset":
                    val = _parse_finite_float(raw_val)
                    if val is not None:
                        abs_val = abs(val)
                        prev = current["dc_offset_abs"]
                        current["dc_offset_abs"] = abs_val if prev is None else max(prev, abs_val)
                elif metric == "Flat_factor":
                    val = _parse_finite_float(raw_val)
                    if val is not None:
                        current["flat_factor_max"] = max(float(current["flat_factor_max"]), val)
                elif metric == "Number of NaNs":
                    val = _parse_finite_float(raw_val)
                    if val is not None:
                        current["nan_count"] += int(val)
                elif metric == "Number of Infs":
                    val = _parse_finite_float(raw_val)
                    if val is not None:
                        current["inf_count"] += int(val)

    flush_current()
    return windows


def _analyze_hum_spectrum(
    slices: list[np.ndarray],
    *,
    sample_rate: int = _HUM_SAMPLE_RATE,
    sample_source: str,
) -> dict[str, Any]:
    """Detect stationary 50 Hz or 60 Hz mains hum and harmonics from pause PCM slices."""

    if not slices:
        return {
            "detected": False,
            "frequency_hz": None,
            "fundamental_prominence_db": None,
            "fundamental_level_db": None,
            "harmonics_detected_hz": [],
            "slices_analyzed": 0,
            "sample_source": sample_source,
            "confidence": "unavailable",
        }

    candidate_stats: dict[int, dict[str, list[float]]] = {
        50: {"f1_prom": [], "f1_lvl": [], "f2_prom": [], "f3_prom": []},
        60: {"f1_prom": [], "f1_lvl": [], "f2_prom": [], "f3_prom": []},
    }
    valid_slices = 0

    for pcm in slices:
        if pcm.size < int(sample_rate * _HUM_MIN_SLICE_SECONDS):
            continue
        arr = pcm.astype(np.float64, copy=False)
        arr = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(arr * arr)))
        if not math.isfinite(rms) or rms <= 1e-7:
            # Pure digital silence slice: no hum present in this slice.
            valid_slices += 1
            for base in (50, 60):
                candidate_stats[base]["f1_prom"].append(0.0)
                candidate_stats[base]["f1_lvl"].append(-120.0)
                candidate_stats[base]["f2_prom"].append(0.0)
                candidate_stats[base]["f3_prom"].append(0.0)
            continue

        valid_slices += 1
        window = np.hanning(arr.size)
        coherent_gain = float(np.sum(window)) / 2.0
        spectrum = np.fft.rfft(arr * window)
        mag = np.abs(spectrum) / max(coherent_gain, 1e-12)
        db = 20.0 * np.log10(np.maximum(mag, 1e-12))
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sample_rate))

        def band_prominence(center_hz: float) -> tuple[float, float]:
            peak_mask = (freqs >= center_hz - 1.5) & (freqs <= center_hz + 1.5)
            floor_mask = (
                ((freqs >= center_hz - 12.0) & (freqs < center_hz - 3.0))
                | ((freqs > center_hz + 3.0) & (freqs <= center_hz + 12.0))
            )
            if not np.any(peak_mask) or not np.any(floor_mask):
                return 0.0, -120.0
            peak_db = float(np.max(db[peak_mask]))
            floor_db = float(np.median(db[floor_mask]))
            return peak_db - floor_db, peak_db

        for base in (50, 60):
            f1_prom, f1_lvl = band_prominence(float(base))
            f2_prom, _ = band_prominence(float(base * 2))
            f3_prom, _ = band_prominence(float(base * 3))
            candidate_stats[base]["f1_prom"].append(f1_prom)
            candidate_stats[base]["f1_lvl"].append(f1_lvl)
            candidate_stats[base]["f2_prom"].append(f2_prom)
            candidate_stats[base]["f3_prom"].append(f3_prom)

    if valid_slices == 0:
        return {
            "detected": False,
            "frequency_hz": None,
            "fundamental_prominence_db": None,
            "fundamental_level_db": None,
            "harmonics_detected_hz": [],
            "slices_analyzed": 0,
            "sample_source": sample_source,
            "confidence": "unavailable",
        }

    best_base: int | None = None
    best_score = -1.0
    best_summary: dict[str, Any] = {}

    for base in (50, 60):
        stats = candidate_stats[base]
        f1_prom = float(np.median(stats["f1_prom"]))
        f1_lvl = float(np.median(stats["f1_lvl"]))
        f2_prom = float(np.median(stats["f2_prom"]))
        f3_prom = float(np.median(stats["f3_prom"]))
        harmonics: list[int] = []
        if f2_prom >= 8.0:
            harmonics.append(base * 2)
        if f3_prom >= 8.0:
            harmonics.append(base * 3)

        # Require an audible fundamental above -75 dBFS and strong narrowband prominence.
        # Either harmonic confirmation (f1 >= 12 dB + >=1 harmonic >= 8 dB)
        # or very strong stationary fundamental (f1 >= 18 dB).
        is_detected = (
            f1_lvl > -75.0
            and (
                (f1_prom >= 12.0 and len(harmonics) >= 1)
                or f1_prom >= 18.0
            )
        )
        score = f1_prom + 0.5 * max(0.0, f2_prom) + 0.25 * max(0.0, f3_prom)
        if is_detected and score > best_score:
            best_score = score
            best_base = base
            confidence = (
                "confirmed"
                if sample_source == "pause_intervals" and (len(harmonics) >= 1 or f1_prom >= 22.0)
                else "probable"
            )
            best_summary = {
                "detected": True,
                "frequency_hz": base,
                "fundamental_prominence_db": round(f1_prom, 2),
                "fundamental_level_db": round(f1_lvl, 2),
                "harmonics_detected_hz": harmonics,
                "slices_analyzed": valid_slices,
                "sample_source": sample_source,
                "confidence": confidence,
            }

    if best_base is not None:
        return best_summary

    return {
        "detected": False,
        "frequency_hz": None,
        "fundamental_prominence_db": round(
            max(
                float(np.median(candidate_stats[50]["f1_prom"])),
                float(np.median(candidate_stats[60]["f1_prom"])),
            ),
            2,
        ),
        "fundamental_level_db": None,
        "harmonics_detected_hz": [],
        "slices_analyzed": valid_slices,
        "sample_source": sample_source,
        "confidence": "confirmed" if sample_source == "pause_intervals" else "probable",
    }


def _select_hum_slice_ranges(
    silence_intervals: list[dict[str, float]],
    windows: list[dict[str, Any]],
    *,
    duration_seconds: float,
) -> tuple[list[tuple[float, float]], str]:
    """Choose up to 3 bounded quiet intervals for FFT hum analysis."""

    candidates: list[tuple[float, float]] = []
    # Prefer true pause intervals from silencedetect, trimmed by 0.1s at edges.
    sorted_pauses = sorted(
        silence_intervals,
        key=lambda item: float(item.get("duration_seconds", 0.0)),
        reverse=True,
    )
    for pause in sorted_pauses:
        start = float(pause["start_seconds"])
        end = float(pause["end_seconds"])
        span = end - start
        if span < _HUM_MIN_SLICE_SECONDS:
            continue
        margin = 0.1 if span >= _HUM_MIN_SLICE_SECONDS + 0.2 else 0.0
        slice_start = start + margin
        slice_dur = min(_HUM_SLICE_SECONDS, max(_HUM_MIN_SLICE_SECONDS, end - margin - slice_start))
        if slice_start + slice_dur <= duration_seconds + 0.05:
            candidates.append((round(slice_start, 3), round(slice_dur, 3)))
        if len(candidates) >= _HUM_MAX_SLICES:
            break

    if candidates:
        return candidates, "pause_intervals"

    # Fallback: pick up to 2 quietest finite windows (lower confidence because speech may be continuous).
    finite_windows = [w for w in windows if w.get("rms_db") is not None]
    if not finite_windows:
        return [], "unavailable"
    finite_windows.sort(key=lambda w: float(w["rms_db"]))
    fallback_ranges: list[tuple[float, float]] = []
    for win in finite_windows[:2]:
        start = float(win["start_seconds"])
        end = float(win["end_seconds"])
        dur = min(_HUM_SLICE_SECONDS, max(_HUM_MIN_SLICE_SECONDS, end - start))
        if start + dur <= duration_seconds + 0.05:
            fallback_ranges.append((round(start, 3), round(dur, 3)))
    return fallback_ranges, "quietest_windows_fallback"


def _is_valid_cached_audio_qa(
    payload: Any,
    fingerprint: SourceFingerprint,
    *,
    audio_stream: int,
    target_profile: str,
    window_seconds: float,
    silence_threshold_db: float,
) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False
    if str(payload.get("fingerprint", "")) != fingerprint.cache_key:
        return False
    if int(payload.get("audio_stream", -1)) != int(audio_stream):
        return False
    if str(payload.get("target_profile", "")) != target_profile:
        return False
    if payload.get("status") not in {"complete", "no_audio"}:
        return False
    errors = payload.get("errors", [])
    if not isinstance(errors, list) or errors:
        return False
    params = payload.get("analysis_params", {})
    if not isinstance(params, dict):
        return False
    try:
        cached_win = float(params.get("window_seconds", -1.0))
        cached_sil = float(params.get("silence_threshold_db", 0.0))
    except (TypeError, ValueError):
        return False
    return (
        math.isclose(cached_win, float(window_seconds), abs_tol=1e-6)
        and math.isclose(cached_sil, float(silence_threshold_db), abs_tol=1e-6)
    )


@dataclass(slots=True)
class _ProbedAudioStream:
    stream_index: int
    codec_name: str | None
    sample_rate: int
    channels: int
    channel_layout: str | None
    bit_rate: int | None
    duration_seconds: float
    total_audio_streams: int


class AudioQAAnalyzer:
    """Streaming Audio QA analyzer backed by FFmpeg, FFprobe, and NumPy."""

    def __init__(
        self,
        settings: Settings,
        layout: CacheLayout,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.settings = settings
        self.layout = layout
        self.runner = runner or SubprocessRunner(
            terminate_grace_seconds=settings.job_cancel_grace_seconds,
            max_output_bytes=settings.max_subprocess_output_bytes,
        )

    def _probe_audio_stream(
        self,
        source: Path,
        *,
        audio_stream: int,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> _ProbedAudioStream | None:
        command = [
            self.settings.ffprobe_bin,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FFMPEG_INPUT_FORMATS,
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ]
        result = self.runner.run(
            command,
            timeout_seconds=self.settings.ffprobe_timeout_seconds,
            cancel_requested=cancel_requested,
        )
        if result.cancelled:
            raise AudioQACancelledError("Audio QA cancelled during ffprobe")
        if result.timed_out:
            raise AudioQAError(f"ffprobe timed out on {source.name}")
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise AudioQAError(f"ffprobe failed (rc={result.returncode}): {detail[:400]}")
        try:
            probe = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise AudioQAError(f"ffprobe returned invalid JSON: {error}") from error

        streams = probe.get("streams") or []
        audio_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
        if not audio_streams:
            return None
        if audio_stream < 0 or audio_stream >= len(audio_streams):
            raise ValueError(
                f"Requested audio_stream={audio_stream} out of range (available audio streams: {len(audio_streams)})"
            )
        selected = audio_streams[audio_stream]
        fmt = probe.get("format") or {}

        duration = _parse_finite_float(selected.get("duration"))
        if duration is None or duration <= 0:
            duration = _parse_finite_float(fmt.get("duration")) or 0.0
        sample_rate_val = _parse_finite_float(selected.get("sample_rate"))
        sample_rate = int(sample_rate_val) if sample_rate_val and sample_rate_val > 0 else 48000
        channels_val = _parse_finite_float(selected.get("channels"))
        channels = max(1, int(channels_val)) if channels_val and channels_val > 0 else 1
        bit_rate_val = _parse_finite_float(selected.get("bit_rate") or fmt.get("bit_rate"))
        bit_rate = int(bit_rate_val) if bit_rate_val and bit_rate_val > 0 else None

        return _ProbedAudioStream(
            stream_index=audio_stream,
            codec_name=str(selected.get("codec_name")) if selected.get("codec_name") else None,
            sample_rate=sample_rate,
            channels=channels,
            channel_layout=str(selected.get("channel_layout")) if selected.get("channel_layout") else None,
            bit_rate=bit_rate,
            duration_seconds=max(0.0, duration),
            total_audio_streams=len(audio_streams),
        )

    def _extract_hum_slices(
        self,
        source: Path,
        *,
        temp_root: Path,
        audio_stream: int,
        ranges: list[tuple[float, float]],
        cpu_threads: int,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> list[np.ndarray]:
        slices: list[np.ndarray] = []
        slice_dir = temp_root / f"hum-slices-{uuid.uuid4().hex[:12]}"
        slice_dir.mkdir(parents=True, exist_ok=True)
        try:
            for idx, (start_seconds, dur_seconds) in enumerate(ranges):
                if cancel_requested and cancel_requested():
                    raise AudioQACancelledError("Audio QA cancelled during hum FFT extraction")
                out_file = slice_dir / f"slice-{idx}.f32"
                command = [
                    self.settings.ffmpeg_bin,
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-max_alloc",
                    "536870912",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    FFMPEG_INPUT_FORMATS,
                    "-threads",
                    str(max(1, cpu_threads)),
                    "-ss",
                    f"{start_seconds:.3f}",
                    "-t",
                    f"{dur_seconds:.3f}",
                    "-i",
                    str(source),
                    "-map",
                    f"0:a:{audio_stream}",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    "1",
                    "-ar",
                    str(_HUM_SAMPLE_RATE),
                    "-f",
                    "f32le",
                    "-y",
                    str(out_file),
                ]
                result = self.runner.run(
                    command,
                    timeout_seconds=min(60.0, self.settings.ffmpeg_timeout_seconds),
                    cancel_requested=cancel_requested,
                )
                if result.cancelled:
                    raise AudioQACancelledError("Audio QA cancelled during hum FFT extraction")
                if result.timed_out or result.returncode != 0 or not out_file.is_file():
                    continue
                raw = out_file.read_bytes()
                usable = len(raw) - (len(raw) % 4)
                if usable >= 4 * int(_HUM_SAMPLE_RATE * _HUM_MIN_SLICE_SECONDS):
                    samples = np.frombuffer(raw[:usable], dtype="<f4")
                    slices.append(samples.copy())
        finally:
            shutil.rmtree(slice_dir, ignore_errors=True)
        return slices

    def analyze(
        self,
        path: str | Path,
        *,
        audio_stream: int = 0,
        target_profile: str = "voiceover",
        window_seconds: float = 1.0,
        long_pause_seconds: float = _LONG_PAUSE_DEFAULT_SECONDS,
        force: bool = False,
        allow_cache_artifact: bool = False,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run streaming Audio QA and persist the result to the source cache entry."""

        profile = normalize_target_profile(target_profile)
        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        win_sec = max(0.25, min(10.0, float(window_seconds)))
        pause_sec = max(0.3, min(30.0, float(long_pause_seconds)))
        silence_threshold_db = float(self.settings.audio_silence_threshold_db)
        silence_min_seconds = max(0.1, float(self.settings.audio_silence_min_seconds))

        fingerprint, entry = self.layout.for_source(
            path,
            allow_cache_artifact=allow_cache_artifact,
        )
        cache_path = audio_qa_cache_path(entry, stream_idx)
        if not force and cache_path.is_file():
            try:
                cached = read_json(cache_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                cached = None
            if _is_valid_cached_audio_qa(
                cached,
                fingerprint,
                audio_stream=stream_idx,
                target_profile=profile,
                window_seconds=win_sec,
                silence_threshold_db=silence_threshold_db,
            ):
                result = dict(cached)
                result["cache_hit"] = True
                result["artifact_path"] = str(cache_path)
                return result

        if progress:
            progress(5.0, "probing_audio_stream")

        probed = self._probe_audio_stream(
            fingerprint.path,
            audio_stream=stream_idx,
            cancel_requested=cancel_requested,
        )
        if probed is None:
            no_audio_payload = {
                "schema_version": SCHEMA_VERSION,
                "status": "no_audio",
                "has_audio": False,
                "path": str(fingerprint.path),
                "fingerprint": fingerprint.cache_key,
                "audio_stream": stream_idx,
                "target_profile": profile,
                "analysis_params": {
                    "window_seconds": win_sec,
                    "silence_threshold_db": silence_threshold_db,
                    "silence_minimum_seconds": silence_min_seconds,
                    "long_pause_seconds": pause_sec,
                },
                "stream_info": None,
                "metrics": None,
                "target_evaluation": None,
                "defects": [],
                "warnings": [
                    {
                        "code": "no_audio_stream",
                        "severity": "high",
                        "confidence": "confirmed",
                        "start_seconds": 0.0,
                        "end_seconds": 0.0,
                        "value": 0,
                        "message": "Input file contains no audio streams.",
                    }
                ],
                "low_energy_pauses": [],
                "windows": [],
                "errors": [],
                "cache_hit": False,
                "artifact_path": str(cache_path),
            }
            atomic_write_json(cache_path, no_audio_payload)
            return no_audio_payload

        power = detect_power_state(self.settings)
        cpu_threads = max(1, int(power.cpu_threads))
        win_samples = max(1024, int(round(probed.sample_rate * win_sec)))
        phase_part = ",aphasemeter=video=0" if probed.channels >= 2 else ""

        filter_complex = (
            f"[0:a:{stream_idx}]asplit=3[a_ebu][a_stat][a_sil];"
            f"[a_ebu]ebur128=peak=true+sample:metadata=1,ametadata=print:file=ebu.txt[o1];"
            f"[a_stat]asetnsamples=n={win_samples}:p=1{phase_part},"
            f"astats=metadata=1:reset=1,ametadata=print:file=meta.txt[o2];"
            f"[a_sil]silencedetect=noise={silence_threshold_db:.1f}dB:d={silence_min_seconds:.2f}[o3]"
        )

        run_temp = entry.temp_dir / f"audio-qa-{uuid.uuid4().hex[:12]}"
        run_temp.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            if progress:
                progress(15.0, "streaming_ffmpeg_analysis")
            null_sink = "NUL" if os.name == "nt" else "/dev/null"
            command = [
                self.settings.ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-v",
                "info",
                "-max_alloc",
                "536870912",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FFMPEG_INPUT_FORMATS,
                "-threads",
                str(cpu_threads),
                "-i",
                str(fingerprint.path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[o1]",
                "-f",
                "null",
                null_sink,
                "-map",
                "[o2]",
                "-f",
                "null",
                null_sink,
                "-map",
                "[o3]",
                "-f",
                "null",
                null_sink,
            ]
            timeout = max(
                float(self.settings.ffmpeg_timeout_seconds),
                min(1800.0, probed.duration_seconds * 0.5 + 60.0),
            )
            ff_result = self.runner.run(
                command,
                cwd=run_temp,
                timeout_seconds=timeout,
                cancel_requested=cancel_requested,
            )
            if ff_result.cancelled:
                raise AudioQACancelledError("Audio QA cancelled during FFmpeg analysis")
            if ff_result.timed_out:
                raise AudioQAError(f"FFmpeg Audio QA timed out after {timeout:.0f}s")
            if ff_result.returncode != 0:
                detail = (ff_result.stderr or ff_result.stdout or "").strip()
                raise AudioQAError(
                    f"FFmpeg Audio QA failed (rc={ff_result.returncode}): {detail[-400:]}"
                )

            if progress:
                progress(65.0, "parsing_streamed_metrics")

            stderr_text = ff_result.stderr if isinstance(ff_result.stderr, str) else ""
            ebu_summary = _parse_ebur128_summary(stderr_text)
            silence_intervals = _parse_silencedetect_stderr(
                stderr_text,
                duration_seconds=probed.duration_seconds,
            )
            ebu_frames = _stream_ebu_metadata(
                run_temp / "ebu.txt",
                duration_seconds=probed.duration_seconds,
            )
            windows = _stream_astats_metadata(
                run_temp / "meta.txt",
                window_seconds=win_sec,
                duration_seconds=probed.duration_seconds,
                channels=probed.channels,
            )
        finally:
            shutil.rmtree(run_temp, ignore_errors=True)

        if progress:
            progress(80.0, "analyzing_hum_spectrum")

        # Determine if file is pure digital silence.
        finite_rms = [float(w["rms_db"]) for w in windows if w["rms_db"] is not None]
        is_pure_silence = (
            ebu_summary["sample_peak_dbfs"] is None
            and ebu_summary["true_peak_dbtp"] is None
            and not finite_rms
        )

        if is_pure_silence:
            integrated_lufs = None
            loudness_range_lu = None
            sample_peak_dbfs = None
            true_peak_dbtp = None
            momentary_max_lufs = None
            short_term_max_lufs = None
            short_term_min_lufs = None
        else:
            integrated_lufs = _round_or_none(ebu_summary["integrated_lufs"], 2)
            # FFmpeg outputs -70.0 LUFS with threshold 0.0 when below absolute gate.
            if (
                integrated_lufs is not None
                and integrated_lufs <= -69.9
                and ebu_summary.get("integrated_threshold_lufs") == 0.0
            ):
                integrated_lufs = None
            loudness_range_lu = _round_or_none(ebu_summary["loudness_range_lu"], 2)
            sample_peak_dbfs = _round_or_none(ebu_summary["sample_peak_dbfs"], 2)
            true_peak_dbtp = _round_or_none(ebu_summary["true_peak_dbtp"], 2)
            momentary_max_lufs = ebu_frames["momentary_max_lufs"]
            short_term_max_lufs = ebu_frames["short_term_max_lufs"]
            short_term_min_lufs = ebu_frames["short_term_min_lufs"]

        # Hum FFT analysis on bounded pause slices.
        if is_pure_silence:
            hum_report: dict[str, Any] = {
                "detected": False,
                "frequency_hz": None,
                "fundamental_prominence_db": None,
                "fundamental_level_db": None,
                "harmonics_detected_hz": [],
                "slices_analyzed": 0,
                "sample_source": "pure_silence",
                "confidence": "confirmed",
            }
        else:
            hum_ranges, hum_source = _select_hum_slice_ranges(
                silence_intervals,
                windows,
                duration_seconds=probed.duration_seconds,
            )
            hum_slices = (
                self._extract_hum_slices(
                    fingerprint.path,
                    temp_root=entry.temp_dir,
                    audio_stream=stream_idx,
                    ranges=hum_ranges,
                    cpu_threads=cpu_threads,
                    cancel_requested=cancel_requested,
                )
                if hum_ranges
                else []
            )
            hum_report = _analyze_hum_spectrum(hum_slices, sample_source=hum_source)

        if progress:
            progress(92.0, "evaluating_defects_and_profile")

        # Aggregate window stats.
        rms_mean_db = _round_or_none(float(np.mean(finite_rms)), 2) if finite_rms else None
        rms_max_db = _round_or_none(float(np.max(finite_rms)), 2) if finite_rms else None
        dc_values = [float(w["dc_offset"]) for w in windows if w["dc_offset"] is not None]
        dc_offset_max_abs = _round_or_none(max(dc_values), 5) if dc_values else 0.0
        nan_total = sum(int(w["nan_count"]) for w in windows)
        inf_total = sum(int(w["inf_count"]) for w in windows)

        # Phase correlation and channel imbalance (stereo/multichannel only).
        phase_values = [
            float(w["phase_correlation"])
            for w in windows
            if w["phase_correlation"] is not None and w["rms_db"] is not None and float(w["rms_db"]) > silence_threshold_db
        ]
        phase_mean = _round_or_none(float(np.mean(phase_values)), 4) if phase_values else None
        phase_min = _round_or_none(float(np.min(phase_values)), 4) if phase_values else None

        active_imbalances = [
            float(w["channel_imbalance_db"])
            for w in windows
            if w["channel_imbalance_db"] is not None and w["rms_db"] is not None and float(w["rms_db"]) > silence_threshold_db
        ]
        channel_imbalance_db = (
            _round_or_none(float(np.median(active_imbalances)), 2)
            if active_imbalances
            else None
        )

        # Noise floor & SNR proxy estimation (explicitly documented limitations).
        active_rms = [r for r in finite_rms if r > silence_threshold_db]
        quiet_rms: list[float] = []
        for w in windows:
            w_rms = w["rms_db"]
            if w_rms is None:
                continue
            w_start = float(w["start_seconds"])
            w_end = float(w["end_seconds"])
            in_silence = any(
                float(iv["start_seconds"]) <= w_start + 0.05
                and w_end <= float(iv["end_seconds"]) + 0.05
                for iv in silence_intervals
            )
            if in_silence or float(w_rms) <= silence_threshold_db:
                quiet_rms.append(float(w_rms))

        if not quiet_rms and not silence_intervals and len(finite_rms) >= 4:
            # Fallback to quietest 15% of finite windows only when no digital-zero pauses exist.
            cutoff = max(1, int(len(finite_rms) * 0.15))
            quiet_rms = sorted(finite_rms)[:cutoff]
            snr_confidence = "low"
        elif quiet_rms and active_rms:
            snr_confidence = "probable"
        else:
            snr_confidence = "unavailable"

        active_level_db = (
            _round_or_none(float(np.percentile(active_rms, 90)), 2)
            if active_rms
            else None
        )
        noise_floor_db = (
            _round_or_none(float(np.percentile(quiet_rms, 20)), 2)
            if quiet_rms
            else None
        )
        estimated_snr_db = (
            _round_or_none(active_level_db - noise_floor_db, 2)
            if active_level_db is not None and noise_floor_db is not None
            else None
        )

        snr_estimation = {
            "estimated_snr_db": estimated_snr_db,
            "active_level_db": active_level_db,
            "noise_floor_db": noise_floor_db,
            "active_window_count": len(active_rms),
            "quiet_window_count": len(quiet_rms),
            "method": "energy_percentile_proxy",
            "confidence": snr_confidence,
            "limitations": [
                "Uses windowed RMS energy percentiles (active p90 vs quiet/pause p20), not neural speech VAD or spectral noise separation.",
                "Continuous speech without pauses or non-stationary background noise can bias the estimate.",
            ],
        }

        # Build structured defects (confirmed / high-confidence) and warnings (probable / advisory).
        defects: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []

        if is_pure_silence:
            warnings.append(
                {
                    "code": "silence_only",
                    "severity": "high",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": None,
                    "message": "Audio stream is completely silent (no finite signal above digital zero).",
                }
            )

        if nan_total > 0 or inf_total > 0:
            defects.append(
                {
                    "code": "corrupted_samples",
                    "severity": "critical",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": {"nan_count": nan_total, "inf_count": inf_total},
                    "message": f"Detected non-finite audio samples (NaN={nan_total}, Inf={inf_total}).",
                }
            )

        # Clipping detection: confirmed digital flat-top near 0 dBFS or hard 0 dBFS clipping
        # vs inter-sample peak warning.  Note: FFmpeg astats Flat_factor counts consecutive
        # samples at the window's *local* peak, which can be > 0 on quiet low-frequency
        # 16-bit signals (quantization plateaus), so we require peak_db >= -0.2 dBFS.
        clipped_windows = [
            w
            for w in windows
            if w["peak_db"] is not None
            and float(w["peak_db"]) >= -0.2
            and (
                (w["flat_factor"] is not None and float(w["flat_factor"]) > 0.0)
                or (
                    float(w["peak_db"]) >= -0.05
                    and true_peak_dbtp is not None
                    and true_peak_dbtp > 0.0
                )
            )
        ]
        max_flat_factor = max(
            (float(w["flat_factor"]) for w in windows if w["flat_factor"] is not None),
            default=0.0,
        )
        for cw in clipped_windows:
            defects.append(
                {
                    "code": "digital_clipping",
                    "severity": "critical",
                    "confidence": "confirmed",
                    "start_seconds": cw["start_seconds"],
                    "end_seconds": cw["end_seconds"],
                    "value": {
                        "peak_db": cw["peak_db"],
                        "flat_factor": cw["flat_factor"],
                    },
                    "message": (
                        f"Confirmed digital clipping in window {cw['start_seconds']:.1f}-{cw['end_seconds']:.1f}s "
                        f"(peak={cw['peak_db']} dBFS, flat_factor={cw['flat_factor']})."
                    ),
                }
            )

        if not clipped_windows and true_peak_dbtp is not None and true_peak_dbtp > -0.3:
            warnings.append(
                {
                    "code": "probable_intersample_clipping",
                    "severity": "medium",
                    "confidence": "probable",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": true_peak_dbtp,
                    "message": f"True peak ({true_peak_dbtp:.2f} dBTP) is near or above 0 dBTP; inter-sample clipping may occur on DAC/lossy codecs.",
                }
            )

        # DC offset.
        if dc_offset_max_abs is not None and dc_offset_max_abs >= 0.03:
            defects.append(
                {
                    "code": "dc_offset",
                    "severity": "medium",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": dc_offset_max_abs,
                    "message": f"Significant DC offset detected (max abs={dc_offset_max_abs:.4f}).",
                }
            )
        elif dc_offset_max_abs is not None and dc_offset_max_abs >= 0.01:
            warnings.append(
                {
                    "code": "dc_offset_mild",
                    "severity": "low",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": dc_offset_max_abs,
                    "message": f"Mild DC offset detected (max abs={dc_offset_max_abs:.4f}).",
                }
            )

        # Mains hum 50/60 Hz.
        if hum_report["detected"]:
            hum_item = {
                "code": "mains_hum",
                "severity": "high" if hum_report["confidence"] == "confirmed" else "medium",
                "confidence": hum_report["confidence"],
                "start_seconds": 0.0,
                "end_seconds": round(probed.duration_seconds, 3),
                "value": {
                    "frequency_hz": hum_report["frequency_hz"],
                    "prominence_db": hum_report["fundamental_prominence_db"],
                    "harmonics_hz": hum_report["harmonics_detected_hz"],
                },
                "message": (
                    f"Stationary {hum_report['frequency_hz']} Hz mains hum detected "
                    f"(prominence={hum_report['fundamental_prominence_db']} dB, "
                    f"harmonics={hum_report['harmonics_detected_hz']})."
                ),
            }
            if hum_report["confidence"] == "confirmed":
                defects.append(hum_item)
            else:
                warnings.append(hum_item)

        # Phase inversion (stereo/multichannel).
        if probed.channels >= 2:
            inverted_windows = [
                w
                for w in windows
                if w["phase_correlation"] is not None
                and float(w["phase_correlation"]) < -0.5
                and w["rms_db"] is not None
                and float(w["rms_db"]) > silence_threshold_db
            ]
            if inverted_windows or (phase_mean is not None and phase_mean < -0.3):
                first_inv = inverted_windows[0] if inverted_windows else windows[0]
                last_inv = inverted_windows[-1] if inverted_windows else windows[-1]
                defects.append(
                    {
                        "code": "phase_inversion",
                        "severity": "critical",
                        "confidence": "confirmed",
                        "start_seconds": first_inv["start_seconds"],
                        "end_seconds": last_inv["end_seconds"],
                        "value": {
                            "phase_mean": phase_mean,
                            "phase_min": phase_min,
                            "inverted_window_count": len(inverted_windows),
                        },
                        "message": (
                            f"Stereo phase inversion detected (mean={phase_mean}, min={phase_min}); "
                            "mono playback will suffer severe cancellation."
                        ),
                    }
                )

            if channel_imbalance_db is not None and channel_imbalance_db >= 18.0:
                defects.append(
                    {
                        "code": "severe_channel_imbalance",
                        "severity": "high",
                        "confidence": "confirmed",
                        "start_seconds": 0.0,
                        "end_seconds": round(probed.duration_seconds, 3),
                        "value": channel_imbalance_db,
                        "message": f"Severe L/R channel imbalance ({channel_imbalance_db:.1f} dB median difference).",
                    }
                )
            elif channel_imbalance_db is not None and channel_imbalance_db >= 6.0:
                warnings.append(
                    {
                        "code": "channel_imbalance",
                        "severity": "medium",
                        "confidence": "confirmed",
                        "start_seconds": 0.0,
                        "end_seconds": round(probed.duration_seconds, 3),
                        "value": channel_imbalance_db,
                        "message": f"Noticeable L/R channel imbalance ({channel_imbalance_db:.1f} dB median difference).",
                    }
                )

        # Loudness jumps between adjacent active windows.
        loudness_jumps: list[dict[str, Any]] = []
        for idx in range(1, len(windows)):
            prev_rms = windows[idx - 1]["rms_db"]
            curr_rms = windows[idx]["rms_db"]
            if prev_rms is None or curr_rms is None:
                continue
            if float(prev_rms) <= silence_threshold_db or float(curr_rms) <= silence_threshold_db:
                continue
            delta = round(float(curr_rms) - float(prev_rms), 2)
            if abs(delta) >= _LOUDNESS_JUMP_THRESHOLD_DB:
                jump = {
                    "timestamp_seconds": windows[idx]["start_seconds"],
                    "from_rms_db": prev_rms,
                    "to_rms_db": curr_rms,
                    "delta_db": delta,
                }
                loudness_jumps.append(jump)
                warnings.append(
                    {
                        "code": "loudness_jump",
                        "severity": "medium",
                        "confidence": "probable",
                        "start_seconds": windows[idx]["start_seconds"],
                        "end_seconds": windows[idx]["end_seconds"],
                        "value": delta,
                        "message": (
                            f"Abrupt loudness jump ({delta:+.1f} dB) at {windows[idx]['start_seconds']:.1f}s "
                            f"({prev_rms:.1f} -> {curr_rms:.1f} dBFS RMS)."
                        ),
                    }
                )

        # Long pauses (energy-based silencedetect, NOT neural speech VAD).
        long_pauses = [
            iv for iv in silence_intervals if float(iv["duration_seconds"]) >= pause_sec
        ]
        for lp in long_pauses:
            if not is_pure_silence:
                warnings.append(
                    {
                        "code": "long_pause",
                        "severity": "low",
                        "confidence": "probable",
                        "start_seconds": lp["start_seconds"],
                        "end_seconds": lp["end_seconds"],
                        "value": lp["duration_seconds"],
                        "message": (
                            f"Long low-energy pause ({lp['duration_seconds']:.2f}s) from "
                            f"{lp['start_seconds']:.2f}s to {lp['end_seconds']:.2f}s "
                            "(energy-threshold detection, not ML speech VAD)."
                        ),
                    }
                )

        # Low SNR warning.
        if estimated_snr_db is not None and estimated_snr_db < 15.0:
            warnings.append(
                {
                    "code": "low_estimated_snr",
                    "severity": "medium",
                    "confidence": snr_confidence,
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": estimated_snr_db,
                    "message": (
                        f"Low estimated SNR ({estimated_snr_db:.1f} dB via energy percentile proxy; "
                        f"noise floor ~{noise_floor_db:.1f} dBFS)."
                    ),
                }
            )

        # Target loudness profile evaluation.
        prof_cfg = SUPPORTED_TARGET_PROFILES[profile]
        target_lufs = prof_cfg["target_lufs"]
        tolerance_lu = prof_cfg["loudness_tolerance_lu"]
        max_tp = prof_cfg["max_true_peak_dbtp"]

        loudness_delta_db = (
            round(integrated_lufs - target_lufs, 2)
            if integrated_lufs is not None
            else None
        )
        recommended_gain_db = (
            round(target_lufs - integrated_lufs, 2)
            if integrated_lufs is not None
            else None
        )
        meets_loudness = (
            abs(loudness_delta_db) <= tolerance_lu
            if loudness_delta_db is not None
            else False
        )
        meets_true_peak = (
            true_peak_dbtp <= max_tp if true_peak_dbtp is not None else False
        )

        if integrated_lufs is not None and not meets_loudness:
            warnings.append(
                {
                    "code": "loudness_out_of_target",
                    "severity": "medium",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": {
                        "integrated_lufs": integrated_lufs,
                        "target_lufs": target_lufs,
                        "recommended_gain_db": recommended_gain_db,
                    },
                    "message": (
                        f"Integrated loudness ({integrated_lufs:.1f} LUFS) deviates from {profile} target "
                        f"({target_lufs:.1f} ± {tolerance_lu:.1f} LUFS; gain {recommended_gain_db:+.1f} dB)."
                    ),
                }
            )
        if true_peak_dbtp is not None and not meets_true_peak:
            warnings.append(
                {
                    "code": "true_peak_exceeds_target",
                    "severity": "medium",
                    "confidence": "confirmed",
                    "start_seconds": 0.0,
                    "end_seconds": round(probed.duration_seconds, 3),
                    "value": {
                        "true_peak_dbtp": true_peak_dbtp,
                        "max_true_peak_dbtp": max_tp,
                    },
                    "message": (
                        f"True peak ({true_peak_dbtp:.2f} dBTP) exceeds {profile} ceiling ({max_tp:.1f} dBTP)."
                    ),
                }
            )

        elapsed_seconds = round(time.perf_counter() - started, 3)

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "has_audio": True,
            "path": str(fingerprint.path),
            "fingerprint": fingerprint.cache_key,
            "audio_stream": stream_idx,
            "target_profile": profile,
            "analysis_params": {
                "window_seconds": win_sec,
                "silence_threshold_db": silence_threshold_db,
                "silence_minimum_seconds": silence_min_seconds,
                "long_pause_seconds": pause_sec,
                "loudness_jump_threshold_db": _LOUDNESS_JUMP_THRESHOLD_DB,
            },
            "stream_info": {
                "audio_stream": probed.stream_index,
                "total_audio_streams": probed.total_audio_streams,
                "codec_name": probed.codec_name,
                "sample_rate": probed.sample_rate,
                "channels": probed.channels,
                "channel_layout": probed.channel_layout,
                "bit_rate": probed.bit_rate,
                "duration_seconds": round(probed.duration_seconds, 3),
            },
            "metrics": {
                "integrated_lufs": integrated_lufs,
                "short_term_max_lufs": short_term_max_lufs,
                "short_term_min_lufs": short_term_min_lufs,
                "momentary_max_lufs": momentary_max_lufs,
                "loudness_range_lu": loudness_range_lu,
                "true_peak_dbtp": true_peak_dbtp,
                "sample_peak_dbfs": sample_peak_dbfs,
                "rms_mean_db": rms_mean_db,
                "rms_max_db": rms_max_db,
                "dc_offset_max_abs": dc_offset_max_abs,
                "clipping": {
                    "confirmed": len(clipped_windows) > 0,
                    "clipped_window_count": len(clipped_windows),
                    "max_flat_factor": round(max_flat_factor, 4),
                    "probable_intersample_peak": bool(
                        true_peak_dbtp is not None and true_peak_dbtp > -0.3
                    ),
                },
                "noise_and_snr": snr_estimation,
                "mains_hum": hum_report,
                "stereo": {
                    "mono": probed.channels < 2,
                    "phase_correlation_mean": phase_mean,
                    "phase_correlation_min": phase_min,
                    "channel_imbalance_db": channel_imbalance_db,
                },
                "loudness_jump_count": len(loudness_jumps),
                "long_pause_count": len(long_pauses),
                "total_pause_seconds": round(
                    sum(float(iv["duration_seconds"]) for iv in silence_intervals), 3
                ),
            },
            "target_evaluation": {
                "profile": profile,
                "target_lufs": target_lufs,
                "loudness_tolerance_lu": tolerance_lu,
                "max_true_peak_dbtp": max_tp,
                "loudness_delta_db": loudness_delta_db,
                "recommended_gain_db": recommended_gain_db,
                "meets_loudness_target": meets_loudness,
                "meets_true_peak_target": meets_true_peak,
            },
            "defects": defects,
            "warnings": warnings,
            "loudness_jumps": loudness_jumps,
            "low_energy_pauses": {
                "method": "ffmpeg_silencedetect_energy_threshold",
                "silence_threshold_db": silence_threshold_db,
                "long_pause_threshold_seconds": pause_sec,
                "intervals": silence_intervals,
                "long_pauses": long_pauses,
            },
            "windows": windows,
            "performance": {
                "elapsed_seconds": elapsed_seconds,
                "cpu_threads": cpu_threads,
                "power_mode": power.effective_mode,
            },
            "errors": [],
            "cache_hit": False,
            "artifact_path": str(cache_path),
        }

        atomic_write_json(cache_path, payload)
        if progress:
            progress(100.0, "audio_qa_complete")
        return payload

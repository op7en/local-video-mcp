"""Loudness-matched A/B comparison between original and processed audio versions.

Reuses cached :mod:`video_mcp.audio_qa` measurements and computes bounded
loudness-matched spectral band deltas and FFT cross-correlation lag via NumPy.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np

from .security import FFMPEG_INPUT_FORMATS
from .audio_qa import AudioQAAnalyzer
from .cache import CacheLayout
from .config import Settings
from .resources import detect_power_state
from .subprocesses import SubprocessRunner


SCHEMA_VERSION = 1

_COMPARE_SAMPLE_RATE = 48000
_COMPARE_SLICE_SECONDS = 4.0
_SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_bass_20_80hz", 20.0, 80.0),
    ("low_hum_80_250hz", 80.0, 250.0),
    ("mid_voice_250_2000hz", 250.0, 2000.0),
    ("presence_2000_6000hz", 2000.0, 6000.0),
    ("air_6000_16000hz", 6000.0, 16000.0),
)


def _delta(after: Any, before: Any, digits: int = 3) -> float | None:
    if (
        isinstance(after, (int, float))
        and isinstance(before, (int, float))
        and math.isfinite(float(after))
        and math.isfinite(float(before))
    ):
        return round(float(after) - float(before), digits)
    return None


def _pick_active_slice_start(qa: dict[str, Any], duration: float) -> float:
    """Pick the start timestamp of the loudest active window for A/B alignment."""

    windows = qa.get("windows") or []
    best_start = 0.0
    best_rms = -999.0
    for win in windows:
        if not isinstance(win, dict):
            continue
        rms = win.get("rms_db")
        if isinstance(rms, (int, float)) and math.isfinite(float(rms)) and float(rms) > best_rms:
            best_rms = float(rms)
            best_start = float(win.get("start_seconds") or 0.0)
    max_start = max(0.0, duration - _COMPARE_SLICE_SECONDS)
    return round(min(best_start, max_start), 3)


def _compute_lag_and_spectral_deltas(
    orig: np.ndarray,
    proc: np.ndarray,
    *,
    sample_rate: int = _COMPARE_SAMPLE_RATE,
    loudness_match_gain_db: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute cross-correlation lag and loudness-matched spectral band deltas."""

    n = min(orig.size, proc.size)
    if n < sample_rate // 4:
        return (
            {"lag_samples": None, "lag_ms": None, "correlation_peak": None},
            {"loudness_matched": False, "bands_db_delta": {}},
        )

    a = orig[:n].astype(np.float64, copy=False)
    b = proc[:n].astype(np.float64, copy=False)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))

    rms_a = float(np.sqrt(np.mean(a * a)))
    rms_b = float(np.sqrt(np.mean(b * b)))
    if rms_a <= 1e-7 or rms_b <= 1e-7:
        return (
            {"lag_samples": 0, "lag_ms": 0.0, "correlation_peak": None},
            {"loudness_matched": False, "bands_db_delta": {}},
        )

    # Apply loudness-matching gain to processed slice (fallback to RMS match if LUFS unavailable).
    if loudness_match_gain_db is not None and math.isfinite(loudness_match_gain_db):
        gain_lin = 10.0 ** (loudness_match_gain_db / 20.0)
        b_matched = b * gain_lin
        match_method = "lufs_matched"
    else:
        b_matched = b * (rms_a / rms_b)
        match_method = "rms_matched"

    # FFT cross-correlation limited to +/- 250 ms lag search window.
    max_lag = min(n // 2, int(round(0.25 * sample_rate)))
    fft_size = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    fa = np.fft.rfft(a, n=fft_size)
    fb = np.fft.rfft(b_matched, n=fft_size)
    corr = np.fft.irfft(fb * np.conj(fa), n=fft_size)
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b_matched)), 1e-12)
    corr_norm = corr / denom

    pos_part = corr_norm[: max_lag + 1]
    neg_part = corr_norm[-max_lag:]
    combined = np.concatenate([neg_part, pos_part])
    best_idx = int(np.argmax(np.abs(combined)))
    lag_samples = best_idx - max_lag
    lag_ms = round((lag_samples / float(sample_rate)) * 1000.0, 3)
    corr_peak = round(float(combined[best_idx]), 4)

    # Spectral band energy comparison (Hann-windowed Welch-like single block on matched signals).
    win = np.hanning(n)
    spec_a = np.abs(np.fft.rfft(a * win)) ** 2
    spec_b = np.abs(np.fft.rfft(b_matched * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))

    band_deltas: dict[str, float | None] = {}
    for name, f_lo, f_hi in _SPECTRAL_BANDS:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            band_deltas[name] = None
            continue
        ea = float(np.mean(spec_a[mask]))
        eb = float(np.mean(spec_b[mask]))
        if ea <= 1e-18 and eb <= 1e-18:
            band_deltas[name] = 0.0
        else:
            db_a = 10.0 * math.log10(max(ea, 1e-18))
            db_b = 10.0 * math.log10(max(eb, 1e-18))
            band_deltas[name] = round(db_b - db_a, 2)

    return (
        {
            "lag_samples": int(lag_samples),
            "lag_ms": lag_ms,
            "correlation_peak": corr_peak,
        },
        {
            "loudness_matched": True,
            "match_method": match_method,
            "bands_db_delta": band_deltas,
        },
    )


class AudioVersionComparator:
    """Compare original vs processed audio at matched perceived loudness."""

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
        self.qa = AudioQAAnalyzer(settings, layout, self.runner)

    def _extract_mono_f32_slice(
        self,
        source: Path,
        *,
        audio_stream: int,
        start_seconds: float,
        duration_seconds: float,
        temp_dir: Path,
        cpu_threads: int,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        out_file = temp_dir / f"cmp-{uuid.uuid4().hex[:10]}.f32"
        cmd = [
            self.settings.ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-max_alloc",
            str(self.settings.ffmpeg_max_alloc_bytes),
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FFMPEG_INPUT_FORMATS,
            "-threads",
            str(max(1, cpu_threads)),
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-t",
            f"{max(0.25, duration_seconds):.3f}",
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
            str(_COMPARE_SAMPLE_RATE),
            "-f",
            "f32le",
            "-y",
            str(out_file),
        ]
        res = self.runner.run(
            cmd,
            timeout_seconds=min(60.0, self.settings.ffmpeg_timeout_seconds),
            cancel_requested=cancel_requested,
        )
        if res.returncode != 0 or not out_file.is_file():
            return np.zeros(0, dtype=np.float32)
        raw = out_file.read_bytes()
        usable = len(raw) - (len(raw) % 4)
        return np.frombuffer(raw[:usable], dtype="<f4").copy() if usable >= 4 else np.zeros(0, dtype=np.float32)

    def compare(
        self,
        original_path: str | Path,
        processed_path: str | Path,
        *,
        original_audio_stream: int = 0,
        processed_audio_stream: int = 0,
        target_profile: str = "voiceover",
        allow_processed_cache_artifact: bool = False,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run loudness-matched A/B comparison between original and processed audio."""

        orig_fp, orig_entry = self.layout.for_source(original_path)
        proc_fp, _ = self.layout.for_source(
            processed_path,
            allow_cache_artifact=allow_processed_cache_artifact,
        )

        orig_qa = self.qa.analyze(
            orig_fp.path,
            audio_stream=int(original_audio_stream),
            target_profile=target_profile,
            cancel_requested=cancel_requested,
        )
        proc_qa = self.qa.analyze(
            proc_fp.path,
            audio_stream=int(processed_audio_stream),
            target_profile=target_profile,
            allow_cache_artifact=allow_processed_cache_artifact,
            cancel_requested=cancel_requested,
        )

        om = orig_qa.get("metrics") or {}
        pm = proc_qa.get("metrics") or {}
        os_info = orig_qa.get("stream_info") or {}
        ps_info = proc_qa.get("stream_info") or {}

        orig_lufs = om.get("integrated_lufs")
        proc_lufs = pm.get("integrated_lufs")
        loudness_match_gain_db = _delta(orig_lufs, proc_lufs, digits=2)

        orig_dur = float(os_info.get("duration_seconds") or 0.0)
        proc_dur = float(ps_info.get("duration_seconds") or 0.0)
        duration_delta = _delta(proc_dur, orig_dur, digits=4)

        power = detect_power_state(self.settings)
        slice_start = _pick_active_slice_start(orig_qa, orig_dur)
        slice_dur = min(_COMPARE_SLICE_SECONDS, max(0.5, min(orig_dur, proc_dur)))

        temp_dir = orig_entry.temp_dir / f"ab-cmp-{uuid.uuid4().hex[:12]}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            orig_slice = self._extract_mono_f32_slice(
                orig_fp.path,
                audio_stream=int(original_audio_stream),
                start_seconds=slice_start,
                duration_seconds=slice_dur,
                temp_dir=temp_dir,
                cpu_threads=power.cpu_threads,
                cancel_requested=cancel_requested,
            )
            proc_slice = self._extract_mono_f32_slice(
                proc_fp.path,
                audio_stream=int(processed_audio_stream),
                start_seconds=slice_start,
                duration_seconds=slice_dur,
                temp_dir=temp_dir,
                cpu_threads=power.cpu_threads,
                cancel_requested=cancel_requested,
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        alignment, spectral = _compute_lag_and_spectral_deltas(
            orig_slice,
            proc_slice,
            loudness_match_gain_db=loudness_match_gain_db,
        )

        orig_snr = (om.get("noise_and_snr") or {}).get("estimated_snr_db")
        proc_snr = (pm.get("noise_and_snr") or {}).get("estimated_snr_db")
        orig_nf = (om.get("noise_and_snr") or {}).get("noise_floor_db")
        proc_nf = (pm.get("noise_and_snr") or {}).get("noise_floor_db")
        orig_clip = bool((om.get("clipping") or {}).get("confirmed", False))
        proc_clip = bool((pm.get("clipping") or {}).get("confirmed", False))
        orig_phase = (om.get("stereo") or {}).get("phase_correlation_mean")
        proc_phase = (pm.get("stereo") or {}).get("phase_correlation_mean")

        # Heuristic denoising/processing artifact indicators (never claimed as subjective proof).
        artifact_indicators: list[dict[str, Any]] = []
        if proc_clip and not orig_clip:
            artifact_indicators.append(
                {
                    "code": "newly_introduced_clipping",
                    "severity": "critical",
                    "message": "Processed version exhibits confirmed digital clipping not present in the original.",
                }
            )
        if duration_delta is not None and abs(duration_delta) > 0.05:
            artifact_indicators.append(
                {
                    "code": "duration_mismatch",
                    "severity": "high",
                    "value": duration_delta,
                    "message": f"Processed duration differs from original by {duration_delta:+.3f}s.",
                }
            )
        lag_ms = alignment.get("lag_ms")
        if isinstance(lag_ms, (int, float)) and abs(lag_ms) > 5.0:
            artifact_indicators.append(
                {
                    "code": "time_shift_detected",
                    "severity": "medium",
                    "value": lag_ms,
                    "message": f"Cross-correlation detected a {lag_ms:+.2f} ms time offset relative to original.",
                }
            )
        phase_delta = _delta(proc_phase, orig_phase, digits=4)
        if phase_delta is not None and phase_delta < -0.15:
            artifact_indicators.append(
                {
                    "code": "phase_degradation",
                    "severity": "medium",
                    "value": phase_delta,
                    "message": f"Stereo phase correlation dropped by {phase_delta:.3f}.",
                }
            )
        bands = spectral.get("bands_db_delta") or {}
        air_delta = bands.get("air_6000_16000hz")
        if isinstance(air_delta, (int, float)) and air_delta < -6.0:
            artifact_indicators.append(
                {
                    "code": "excessive_high_frequency_loss",
                    "severity": "medium",
                    "value": air_delta,
                    "message": f"High-frequency energy (6-16 kHz) dropped by {air_delta:.1f} dB at matched loudness; possible over-denoising.",
                }
            )
        presence_delta = bands.get("presence_2000_6000hz")
        if isinstance(presence_delta, (int, float)) and presence_delta < -4.5:
            artifact_indicators.append(
                {
                    "code": "presence_muffling",
                    "severity": "medium",
                    "value": presence_delta,
                    "message": f"Voice presence band (2-6 kHz) dropped by {presence_delta:.1f} dB at matched loudness.",
                }
            )

        return {
            "schema_version": SCHEMA_VERSION,
            "original_path": str(orig_fp.path),
            "processed_path": str(proc_fp.path),
            "original_audio_stream": int(original_audio_stream),
            "processed_audio_stream": int(processed_audio_stream),
            "loudness_match_gain_db": loudness_match_gain_db,
            "metrics_comparison": {
                "integrated_lufs": {
                    "original": orig_lufs,
                    "processed": proc_lufs,
                    "delta": _delta(proc_lufs, orig_lufs, digits=2),
                },
                "true_peak_dbtp": {
                    "original": om.get("true_peak_dbtp"),
                    "processed": pm.get("true_peak_dbtp"),
                    "delta": _delta(pm.get("true_peak_dbtp"), om.get("true_peak_dbtp"), digits=2),
                },
                "noise_floor_db": {
                    "original": orig_nf,
                    "processed": proc_nf,
                    "delta": _delta(proc_nf, orig_nf, digits=2),
                },
                "estimated_snr_db": {
                    "original": orig_snr,
                    "processed": proc_snr,
                    "delta": _delta(proc_snr, orig_snr, digits=2),
                    "method": "energy_percentile_proxy",
                },
                "clipping": {
                    "original_confirmed": orig_clip,
                    "processed_confirmed": proc_clip,
                },
                "loudness_range_lu": {
                    "original": om.get("loudness_range_lu"),
                    "processed": pm.get("loudness_range_lu"),
                    "delta": _delta(
                        pm.get("loudness_range_lu"), om.get("loudness_range_lu"), digits=2
                    ),
                },
                "phase_correlation_mean": {
                    "original": orig_phase,
                    "processed": proc_phase,
                    "delta": phase_delta,
                },
                "duration_seconds": {
                    "original": round(orig_dur, 4),
                    "processed": round(proc_dur, 4),
                    "delta": duration_delta,
                },
            },
            "alignment": {
                "slice_start_seconds": slice_start,
                "slice_duration_seconds": round(slice_dur, 3),
                **alignment,
            },
            "spectral_comparison": spectral,
            "artifact_indicators": artifact_indicators,
            "methodology_disclaimer": (
                "Objective and heuristic acoustic metrics compare measurable signal properties "
                "at matched loudness; they do not prove subjective speech quality improvement."
            ),
        }

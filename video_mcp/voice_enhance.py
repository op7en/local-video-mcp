"""Modular CPU voice enhancement and mastering pipeline (FFmpeg + optional DeepFilterNet3).

Produces DaVinci Resolve-ready WAV files inside the project-local cache (and an
optional validated export path) without ever modifying the original source media.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import uuid

from .security import FFMPEG_INPUT_FORMATS
from .audio_qa import AudioQAAnalyzer, AudioQACancelledError
from .cache import (
    CacheEntryPaths,
    CacheLayout,
    SourceFingerprint,
    atomic_write_json,
    read_json,
    replace_file,
)
from .config import Settings
from .deepfilter import (
    DEEPFILTER_SAMPLE_RATE,
    DeepFilterNet3Adapter,
    DeepFilterNetCancelledError,
)
from .resources import check_resource_preflight, detect_power_state
from .security import validate_source_path
from .subprocesses import SubprocessRunner


SCHEMA_VERSION = 1

SUPPORTED_BACKENDS = frozenset({"ffmpeg_afftdn", "deepfilternet3"})

ENHANCEMENT_PROFILES: dict[str, dict[str, Any]] = {
    "light": {
        "target_lufs": -16.0,
        "true_peak_dbtp": -1.5,
        "lra": 12.0,
        "highpass_hz": 70.0,
        "denoise_mode": "auto",
        "afftdn_nr_db": 6.0,
        "atten_lim_db": 12.0,
        "compress": False,
        "compressor_ratio": 2.0,
        "deess": False,
        "hum_notch": "auto",
        "sample_rate": 48000,
        "bit_depth": 24,
    },
    "voiceover": {
        "target_lufs": -16.0,
        "true_peak_dbtp": -1.5,
        "lra": 11.0,
        "highpass_hz": 80.0,
        "denoise_mode": "auto",
        "afftdn_nr_db": 10.0,
        "atten_lim_db": 18.0,
        "compress": True,
        "compressor_ratio": 2.5,
        "deess": False,
        "hum_notch": "auto",
        "sample_rate": 48000,
        "bit_depth": 24,
    },
    "youtube": {
        "target_lufs": -14.0,
        "true_peak_dbtp": -1.0,
        "lra": 11.0,
        "highpass_hz": 80.0,
        "denoise_mode": "auto",
        "afftdn_nr_db": 10.0,
        "atten_lim_db": 18.0,
        "compress": True,
        "compressor_ratio": 3.0,
        "deess": True,
        "hum_notch": "auto",
        "sample_rate": 48000,
        "bit_depth": 24,
    },
}

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


class VoiceEnhanceError(RuntimeError):
    """Raised when voice enhancement fails."""


class VoiceEnhanceCancelledError(VoiceEnhanceError):
    """Raised when voice enhancement is cancelled cooperatively."""


def normalize_enhance_profile(profile: str | None) -> str:
    name = (profile or "voiceover").strip().lower().replace("-", "_")
    if name not in ENHANCEMENT_PROFILES and name != "custom":
        allowed = ", ".join([*sorted(ENHANCEMENT_PROFILES), "custom"])
        raise ValueError(f"Unsupported profile '{profile}'. Allowed: {allowed}")
    return name


def normalize_enhance_backend(backend: str | None) -> str:
    name = (backend or "ffmpeg_afftdn").strip().lower().replace("-", "_")
    if name not in SUPPORTED_BACKENDS:
        allowed = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise ValueError(f"Unsupported backend '{backend}'. Allowed: {allowed}")
    return name


def resolve_enhancement_params(
    profile: str,
    custom_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and merge profile defaults with optional custom overrides."""

    prof = normalize_enhance_profile(profile)
    base = dict(ENHANCEMENT_PROFILES["voiceover" if prof == "custom" else prof])
    if not custom_params:
        return base
    if not isinstance(custom_params, Mapping):
        raise ValueError("custom_params must be an object/mapping")

    def _bounded_float(key: str, low: float, high: float) -> None:
        if key not in custom_params:
            return
        val = float(custom_params[key])
        if not math.isfinite(val) or val < low or val > high:
            raise ValueError(f"{key} must be finite and between {low} and {high}")
        base[key] = val

    _bounded_float("target_lufs", -30.0, -8.0)
    _bounded_float("true_peak_dbtp", -6.0, -0.5)
    _bounded_float("lra", 3.0, 20.0)
    if "highpass_hz" in custom_params:
        hp = float(custom_params["highpass_hz"])
        if not math.isfinite(hp) or (hp != 0.0 and (hp < 20.0 or hp > 200.0)):
            raise ValueError("highpass_hz must be 0 (disabled) or between 20 and 200")
        base["highpass_hz"] = hp
    _bounded_float("afftdn_nr_db", 0.0, 20.0)
    _bounded_float("atten_lim_db", 0.0, 40.0)
    _bounded_float("compressor_ratio", 1.2, 6.0)

    if "denoise_mode" in custom_params:
        dm = str(custom_params["denoise_mode"]).strip().lower()
        if dm not in {"auto", "on", "off"}:
            raise ValueError("denoise_mode must be 'auto', 'on', or 'off'")
        base["denoise_mode"] = dm
    if "hum_notch" in custom_params:
        hn = str(custom_params["hum_notch"]).strip().lower()
        if hn not in {"auto", "50", "60", "off"}:
            raise ValueError("hum_notch must be 'auto', '50', '60', or 'off'")
        base["hum_notch"] = hn
    for bool_key in ("compress", "deess"):
        if bool_key in custom_params:
            base[bool_key] = bool(custom_params[bool_key])
    if "sample_rate" in custom_params:
        sr = int(custom_params["sample_rate"])
        if sr not in {44100, 48000}:
            raise ValueError("sample_rate must be 44100 or 48000")
        base["sample_rate"] = sr
    if "bit_depth" in custom_params:
        bd = int(custom_params["bit_depth"])
        if bd not in {16, 24}:
            raise ValueError("bit_depth must be 16 or 24")
        base["bit_depth"] = bd

    return base


def enhancement_manifest_path(
    entry: CacheEntryPaths,
    *,
    audio_stream: int = 0,
    profile: str = "voiceover",
) -> Path:
    prof = normalize_enhance_profile(profile)
    return entry.root / "enhanced" / f"enhanced-a{int(audio_stream)}-{prof}.json"


def enhancement_wav_path(
    entry: CacheEntryPaths,
    *,
    audio_stream: int = 0,
    profile: str = "voiceover",
) -> Path:
    prof = normalize_enhance_profile(profile)
    return entry.root / "enhanced" / f"enhanced-a{int(audio_stream)}-{prof}.wav"


def validate_export_wav_path(
    export_path: str | Path,
    *,
    source_path: Path,
    allowed_roots: tuple[Path, ...],
    require_allowed_roots: bool,
    overwrite: bool,
) -> Path:
    """Validate an optional user WAV export path against path guards and overwrite policy."""

    from .security import reject_link_components, reject_unsafe_path_syntax

    raw = Path(reject_unsafe_path_syntax(export_path))
    if raw.suffix.lower() != ".wav":
        raise ValueError("export_wav_path must end with .wav")
    if not raw.name or raw.name in {".", ".."}:
        raise ValueError("export_wav_path must include a valid filename")
    # Validate the parent directory against allowed roots (output file need not exist yet).
    parent = raw.parent
    validated_parent = validate_source_path(
        parent,
        allowed_roots=allowed_roots,
        require_allowed_roots=require_allowed_roots,
        must_be_file=False,
    )
    resolved = validated_parent / raw.name
    try:
        reject_link_components(resolved)
    except FileNotFoundError:
        pass  # The destination filename can be new.
    if resolved == source_path:
        raise ValueError("export_wav_path must not overwrite the original source media file")
    if resolved.exists() and not overwrite:
        raise FileExistsError(
            f"Export target already exists: {resolved}. Pass overwrite=True to replace it."
        )
    return resolved


def _parse_loudnorm_json(stderr: str) -> dict[str, Any] | None:
    matches = _LOUDNORM_JSON_RE.findall(stderr or "")
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _is_finite_numeric_str(value: Any) -> bool:
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(num)


def _is_valid_cached_enhancement(
    payload: Any,
    fingerprint: SourceFingerprint,
    *,
    audio_stream: int,
    profile: str,
    backend: str,
    params: Mapping[str, Any],
) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False
    if str(payload.get("fingerprint", "")) != fingerprint.cache_key:
        return False
    if int(payload.get("audio_stream", -1)) != int(audio_stream):
        return False
    if str(payload.get("profile", "")) != profile:
        return False
    if str(payload.get("backend_used", "")) != backend:
        return False
    if payload.get("status") not in {"completed", "silence_only"}:
        return False
    if payload.get("parameters") != dict(params):
        return False
    wav_str = payload.get("output_wav_path")
    if not isinstance(wav_str, str) or not Path(wav_str).is_file():
        return False
    return True


class VoiceEnhancer:
    """Modular FFmpeg + optional DeepFilterNet3 voice enhancement engine."""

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
        self.deepfilter = DeepFilterNet3Adapter(settings, self.runner)

    def _run_ffmpeg(
        self,
        args: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> tuple[str, int]:
        command = [
            self.settings.ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-max_alloc",
            str(self.settings.ffmpeg_max_alloc_bytes),
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FFMPEG_INPUT_FORMATS,
            *args,
        ]
        res = self.runner.run(
            command,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            cancel_requested=cancel_requested,
        )
        if res.cancelled:
            raise VoiceEnhanceCancelledError("Voice enhancement cancelled during FFmpeg")
        if res.timed_out:
            raise VoiceEnhanceError(f"FFmpeg timed out after {timeout_seconds:.0f}s")
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[-400:]
            raise VoiceEnhanceError(f"FFmpeg failed (rc={res.returncode}): {detail}")
        return (res.stderr if isinstance(res.stderr, str) else ""), int(res.peak_rss_bytes or 0)

    def enhance(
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
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        """Enhance and master one audio stream to a DaVinci Resolve-ready WAV."""

        stream_idx = int(audio_stream)
        if stream_idx < 0:
            raise ValueError("audio_stream must be >= 0")
        prof = normalize_enhance_profile(profile)
        backend_req = normalize_enhance_backend(backend)
        params = resolve_enhancement_params(prof, custom_params)

        fingerprint, entry = self.layout.for_source(path)
        manifest_file = enhancement_manifest_path(entry, audio_stream=stream_idx, profile=prof)
        cache_wav = enhancement_wav_path(entry, audio_stream=stream_idx, profile=prof)

        validated_export: Path | None = None
        if export_wav_path is not None and str(export_wav_path).strip():
            validated_export = validate_export_wav_path(
                export_wav_path,
                source_path=fingerprint.path,
                allowed_roots=self.settings.allowed_source_roots,
                require_allowed_roots=self.settings.require_allowed_roots,
                overwrite=overwrite,
            )

        # Reuse cached enhancement when valid and force=False.
        if not force and manifest_file.is_file():
            try:
                cached = read_json(manifest_file)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                cached = None
            if _is_valid_cached_enhancement(
                cached,
                fingerprint,
                audio_stream=stream_idx,
                profile=prof,
                backend=backend_req,
                params=params,
            ):
                result = dict(cached)
                if validated_export is not None:
                    self._copy_wav_atomically(Path(result["output_wav_path"]), validated_export)
                    result["exported_wav_path"] = str(validated_export)
                result["cache_hit"] = True
                return result

        check_resource_preflight(
            self.layout.root,
            min_free_ram_mb=self.settings.min_free_ram_mb,
            min_free_disk_mb=self.settings.min_free_disk_mb,
        )

        power = detect_power_state(self.settings)
        cpu_threads = max(1, int(power.cpu_threads))
        started = time.perf_counter()
        peak_rss_bytes = 0
        warnings: list[dict[str, Any]] = []

        if progress:
            progress(5.0, "pre_audio_qa")

        qa_profile = "youtube" if prof == "youtube" else "voiceover"
        try:
            pre_qa = self.qa.analyze(
                fingerprint.path,
                audio_stream=stream_idx,
                target_profile=qa_profile,
                cancel_requested=cancel_requested,
            )
        except AudioQACancelledError as error:
            raise VoiceEnhanceCancelledError(str(error)) from error

        if pre_qa.get("status") == "no_audio" or pre_qa.get("has_audio") is False:
            raise VoiceEnhanceError("Input media contains no audio stream to enhance")

        stream_info = pre_qa.get("stream_info") or {}
        metrics = pre_qa.get("metrics") or {}
        duration_seconds = float(stream_info.get("duration_seconds") or 0.0)
        channels = max(1, int(stream_info.get("channels") or 1))
        target_sr = int(params["sample_rate"])
        pcm_codec = "pcm_s24le" if int(params["bit_depth"]) == 24 else "pcm_s16le"
        timeout = max(
            float(self.settings.ffmpeg_timeout_seconds),
            min(1800.0, duration_seconds * 1.5 + 60.0),
        )

        enhanced_dir = entry.root / "enhanced"
        enhanced_dir.mkdir(parents=True, exist_ok=True)
        run_temp = entry.temp_dir / f"enhance-{uuid.uuid4().hex[:12]}"
        run_temp.mkdir(parents=True, exist_ok=True)

        applied_filters: list[dict[str, Any]] = []
        skipped_filters: list[dict[str, Any]] = []
        deepfilter_stats: dict[str, Any] | None = None
        loudnorm_pass1: dict[str, Any] | None = None
        loudnorm_pass2: dict[str, Any] | None = None
        loudnorm_mode = "skipped"

        try:
            # Handle pure silence safely without amplifying quantization floor or failing loudnorm.
            if metrics.get("integrated_lufs") is None:
                if progress:
                    progress(50.0, "exporting_silence_wav")
                tmp_wav = enhanced_dir / f".tmp-{uuid.uuid4().hex[:12]}.wav"
                try:
                    _, rss = self._run_ffmpeg(
                        [
                            "-threads",
                            str(cpu_threads),
                            "-i",
                            str(fingerprint.path),
                            "-map",
                            f"0:a:{stream_idx}",
                            "-vn",
                            "-sn",
                            "-dn",
                            "-ar",
                            str(target_sr),
                            "-ac",
                            str(channels),
                            "-c:a",
                            pcm_codec,
                            "-y",
                            str(tmp_wav),
                        ],
                        cwd=run_temp,
                        timeout_seconds=timeout,
                        cancel_requested=cancel_requested,
                    )
                    peak_rss_bytes = max(peak_rss_bytes, rss)
                    replace_file(tmp_wav, cache_wav)
                finally:
                    tmp_wav.unlink(missing_ok=True)

                warnings.append(
                    {
                        "code": "silence_only_bypass",
                        "severity": "high",
                        "message": "Input audio is pure silence; bypassed denoising and loudness normalization to preserve clean digital silence.",
                    }
                )
                post_qa = self.qa.analyze(
                    cache_wav,
                    audio_stream=0,
                    target_profile=qa_profile,
                    force=True,
                    allow_cache_artifact=True,
                    cancel_requested=cancel_requested,
                )
                exported_str: str | None = None
                if validated_export is not None:
                    self._copy_wav_atomically(cache_wav, validated_export)
                    exported_str = str(validated_export)

                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "silence_only",
                    "path": str(fingerprint.path),
                    "fingerprint": fingerprint.cache_key,
                    "audio_stream": stream_idx,
                    "profile": prof,
                    "backend_requested": backend_req,
                    "backend_used": backend_req,
                    "parameters": dict(params),
                    "applied_filters": [],
                    "skipped_filters": [{"filter": "all", "reason": "input_is_pure_silence"}],
                    "loudnorm_mode": "skipped_silence",
                    "output_wav_path": str(cache_wav),
                    "exported_wav_path": exported_str,
                    "davinci_resolve_ready": True,
                    "pre_qa_summary": self._compact_qa(pre_qa),
                    "post_qa_summary": self._compact_qa(post_qa),
                    "warnings": warnings,
                    "performance": {
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                        "peak_rss_bytes": peak_rss_bytes,
                        "cpu_threads": cpu_threads,
                        "power_mode": power.effective_mode,
                    },
                    "cache_hit": False,
                    "manifest_path": str(manifest_file),
                }
                atomic_write_json(manifest_file, payload)
                if progress:
                    progress(100.0, "voice_enhance_complete")
                return payload

            # Decide which input file feeds the FFmpeg mastering chain.
            chain_input_path = fingerprint.path
            chain_map_spec = f"0:a:{stream_idx}"

            # Optional DeepFilterNet3 stage (NEVER silently falls back to afftdn!).
            if backend_req == "deepfilternet3":
                if progress:
                    progress(20.0, "preparing_deepfilternet3_input")
                df_in = run_temp / "df3_input_48k.wav"
                df_out = run_temp / "df3_output_48k.wav"
                _, rss = self._run_ffmpeg(
                    [
                        "-threads",
                        str(cpu_threads),
                        "-i",
                        str(fingerprint.path),
                        "-map",
                        f"0:a:{stream_idx}",
                        "-vn",
                        "-sn",
                        "-dn",
                        "-ar",
                        str(DEEPFILTER_SAMPLE_RATE),
                        "-ac",
                        str(channels),
                        "-c:a",
                        "pcm_s16le",
                        "-y",
                        str(df_in),
                    ],
                    cwd=run_temp,
                    timeout_seconds=timeout,
                    cancel_requested=cancel_requested,
                )
                peak_rss_bytes = max(peak_rss_bytes, rss)

                if progress:
                    progress(30.0, "running_deepfilternet3")
                try:
                    deepfilter_stats = self.deepfilter.denoise_wav(
                        df_in,
                        df_out,
                        temp_root=run_temp,
                        atten_lim_db=float(params["atten_lim_db"]),
                        cancel_requested=cancel_requested,
                        progress=(
                            (lambda r: progress(30.0 + 30.0 * r, "running_deepfilternet3"))
                            if progress
                            else None
                        ),
                    )
                except DeepFilterNetCancelledError as error:
                    raise VoiceEnhanceCancelledError(str(error)) from error
                peak_rss_bytes = max(peak_rss_bytes, int(deepfilter_stats.get("peak_rss_bytes") or 0))
                applied_filters.append(
                    {
                        "filter": "deepfilternet3",
                        "atten_lim_db": float(params["atten_lim_db"]),
                        "version": deepfilter_stats.get("version"),
                        "chunks_processed": deepfilter_stats.get("chunks_processed"),
                    }
                )
                chain_input_path = df_out
                chain_map_spec = "0:a:0"

            # Build conditional FFmpeg pre-loudnorm filter chain.
            pre_filters: list[str] = []

            # 1. Conditional mains hum notch (50/60 Hz + harmonics).
            hum_info = metrics.get("mains_hum") or {}
            hum_mode = str(params["hum_notch"])
            hum_freq: int | None = None
            hum_harmonics: list[int] = []
            if hum_mode in {"50", "60"}:
                hum_freq = int(hum_mode)
                hum_harmonics = [hum_freq * 2, hum_freq * 3]
            elif hum_mode == "auto" and hum_info.get("detected") is True:
                hum_freq = int(hum_info["frequency_hz"])
                hum_harmonics = [int(h) for h in (hum_info.get("harmonics_detected_hz") or [])]

            if hum_freq is not None:
                pre_filters.append(f"bandreject=f={hum_freq}:width_type=q:w=15")
                for harm in hum_harmonics:
                    pre_filters.append(f"bandreject=f={harm}:width_type=q:w=18")
                applied_filters.append(
                    {
                        "filter": "hum_notch",
                        "frequency_hz": hum_freq,
                        "harmonics_hz": hum_harmonics,
                    }
                )
            else:
                skipped_filters.append(
                    {"filter": "hum_notch", "reason": "no_mains_hum_detected_or_disabled"}
                )

            # 2. Configurable high-pass filter.
            hp_hz = float(params["highpass_hz"])
            if hp_hz > 0.0:
                pre_filters.append(f"highpass=f={hp_hz:.1f}:p=2")
                applied_filters.append({"filter": "highpass", "frequency_hz": hp_hz})
            else:
                skipped_filters.append({"filter": "highpass", "reason": "disabled"})

            # 3. Conditional FFmpeg afftdn denoising (only for ffmpeg_afftdn backend).
            if backend_req == "ffmpeg_afftdn":
                denoise_mode = str(params["denoise_mode"])
                snr_info = metrics.get("noise_and_snr") or {}
                noise_floor_db = snr_info.get("noise_floor_db")
                est_snr_db = snr_info.get("estimated_snr_db")
                nr_db = float(params["afftdn_nr_db"])

                should_denoise = False
                denoise_reason = "clean_source_detected"
                if denoise_mode == "on" and nr_db > 0.0:
                    should_denoise = True
                    denoise_reason = "explicitly_enabled"
                elif denoise_mode == "auto" and nr_db > 0.0:
                    snr_conf = str(snr_info.get("confidence", "unavailable"))
                    noisy_floor = (
                        snr_conf == "probable"
                        and isinstance(noise_floor_db, (int, float))
                        and math.isfinite(noise_floor_db)
                        and float(noise_floor_db) > -55.0
                    )
                    low_snr = (
                        snr_conf == "probable"
                        and isinstance(est_snr_db, (int, float))
                        and math.isfinite(est_snr_db)
                        and float(est_snr_db) < 32.0
                    )
                    if noisy_floor or low_snr:
                        should_denoise = True
                        denoise_reason = (
                            f"noise_floor={noise_floor_db}dBFS,snr={est_snr_db}dB"
                        )
                elif denoise_mode == "off":
                    denoise_reason = "disabled"

                if should_denoise:
                    # Tune afftdn noise floor from measured pre-QA floor when available;
                    # use static nf (tn=0) when measured so short recordings suppress
                    # stationary noise immediately without waiting for adaptive convergence.
                    if (
                        isinstance(noise_floor_db, (int, float))
                        and math.isfinite(float(noise_floor_db))
                    ):
                        nf_db = max(-80.0, min(-20.0, float(noise_floor_db) + 4.0))
                        pre_filters.append(f"afftdn=nr={nr_db:.1f}:nf={nf_db:.1f}:nt=w:tn=0")
                    else:
                        nf_db = -35.0
                        pre_filters.append(f"afftdn=nr={nr_db:.1f}:nf={nf_db:.1f}:tn=1")
                    applied_filters.append(
                        {
                            "filter": "afftdn",
                            "nr_db": nr_db,
                            "nf_db": round(nf_db, 1),
                            "reason": denoise_reason,
                        }
                    )
                else:
                    skipped_filters.append({"filter": "afftdn", "reason": denoise_reason})

            # 4. Optional gentle compressor.
            if bool(params["compress"]):
                ratio = float(params["compressor_ratio"])
                pre_filters.append(
                    f"acompressor=threshold=-20dB:ratio={ratio:.2f}:attack=10:release=120:makeup=1"
                )
                applied_filters.append({"filter": "acompressor", "ratio": ratio})
            else:
                skipped_filters.append({"filter": "acompressor", "reason": "disabled_in_profile"})

            # 5. Optional gentle de-esser.
            if bool(params["deess"]):
                pre_filters.append("deesser=i=0.25:m=0.5:f=0.5:s=o")
                applied_filters.append({"filter": "deesser", "intensity": 0.25})
            else:
                skipped_filters.append({"filter": "deesser", "reason": "disabled_in_profile"})

            # 6. Two-pass loudnorm with explicit linear-vs-dynamic verification.
            target_i = float(params["target_lufs"])
            target_tp = float(params["true_peak_dbtp"])
            target_lra = float(params["lra"])
            null_sink = "NUL" if os.name == "nt" else "/dev/null"

            if progress:
                progress(62.0, "loudnorm_pass1_measure")

            pass1_filter = ",".join(
                [
                    *pre_filters,
                    f"loudnorm=I={target_i:.2f}:TP={target_tp:.2f}:LRA={target_lra:.2f}:print_format=json",
                ]
            )
            stderr_p1, rss_p1 = self._run_ffmpeg(
                [
                    "-threads",
                    str(cpu_threads),
                    "-i",
                    str(chain_input_path),
                    "-map",
                    chain_map_spec,
                    "-vn",
                    "-sn",
                    "-dn",
                    "-af",
                    pass1_filter,
                    "-f",
                    "null",
                    null_sink,
                ],
                cwd=run_temp,
                timeout_seconds=timeout,
                cancel_requested=cancel_requested,
            )
            peak_rss_bytes = max(peak_rss_bytes, rss_p1)
            loudnorm_pass1 = _parse_loudnorm_json(stderr_p1)

            if progress:
                progress(76.0, "loudnorm_pass2_render")

            if loudnorm_pass1 and all(
                _is_finite_numeric_str(loudnorm_pass1.get(k))
                for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
            ):
                ln_pass2 = (
                    f"loudnorm=I={target_i:.2f}:TP={target_tp:.2f}:LRA={target_lra:.2f}"
                    f":measured_I={loudnorm_pass1['input_i']}"
                    f":measured_TP={loudnorm_pass1['input_tp']}"
                    f":measured_LRA={loudnorm_pass1['input_lra']}"
                    f":measured_thresh={loudnorm_pass1['input_thresh']}"
                    f":offset={loudnorm_pass1['target_offset']}"
                    ":linear=true:print_format=json"
                )
            else:
                ln_pass2 = (
                    f"loudnorm=I={target_i:.2f}:TP={target_tp:.2f}:LRA={target_lra:.2f}"
                    ":print_format=json"
                )
                warnings.append(
                    {
                        "code": "loudnorm_pass1_nonfinite",
                        "severity": "medium",
                        "message": "Pass-1 loudnorm returned non-finite measurements; fell back to single-pass dynamic normalization.",
                    }
                )

            pass2_filter = ",".join([*pre_filters, ln_pass2])
            tmp_wav = enhanced_dir / f".tmp-{uuid.uuid4().hex[:12]}.wav"
            try:
                stderr_p2, rss_p2 = self._run_ffmpeg(
                    [
                        "-threads",
                        str(cpu_threads),
                        "-i",
                        str(chain_input_path),
                        "-map",
                        chain_map_spec,
                        "-vn",
                        "-sn",
                        "-dn",
                        "-af",
                        pass2_filter,
                        "-ar",
                        str(target_sr),
                        "-ac",
                        str(channels),
                        "-c:a",
                        pcm_codec,
                        "-y",
                        str(tmp_wav),
                    ],
                    cwd=run_temp,
                    timeout_seconds=timeout,
                    cancel_requested=cancel_requested,
                )
                peak_rss_bytes = max(peak_rss_bytes, rss_p2)
                loudnorm_pass2 = _parse_loudnorm_json(stderr_p2)
                replace_file(tmp_wav, cache_wav)
            finally:
                tmp_wav.unlink(missing_ok=True)

            actual_norm_type = (
                str(loudnorm_pass2.get("normalization_type", "")).strip().lower()
                if loudnorm_pass2
                else ""
            )
            if actual_norm_type == "linear":
                loudnorm_mode = "linear"
            elif actual_norm_type == "dynamic":
                loudnorm_mode = "dynamic_fallback"
                warnings.append(
                    {
                        "code": "loudnorm_dynamic_fallback",
                        "severity": "medium",
                        "message": (
                            "FFmpeg loudnorm switched from linear to dynamic normalization "
                            "to respect the True Peak ceiling without clipping."
                        ),
                    }
                )
            else:
                loudnorm_mode = "unknown"

            applied_filters.append(
                {
                    "filter": "loudnorm_2pass",
                    "target_lufs": target_i,
                    "true_peak_dbtp": target_tp,
                    "lra": target_lra,
                    "actual_mode": loudnorm_mode,
                }
            )
        finally:
            shutil.rmtree(run_temp, ignore_errors=True)

        if progress:
            progress(90.0, "post_audio_qa_verification")

        # Post-processing Audio QA verification on the rendered WAV.
        post_qa = self.qa.analyze(
            cache_wav,
            audio_stream=0,
            target_profile=qa_profile,
            force=True,
            allow_cache_artifact=True,
            cancel_requested=cancel_requested,
        )
        post_metrics = post_qa.get("metrics") or {}
        post_tp = post_metrics.get("true_peak_dbtp")
        if isinstance(post_tp, (int, float)) and post_tp > float(params["true_peak_dbtp"]) + 0.3:
            warnings.append(
                {
                    "code": "post_true_peak_exceeded",
                    "severity": "medium",
                    "value": post_tp,
                    "message": (
                        f"Post-processing True Peak ({post_tp:.2f} dBTP) slightly exceeds "
                        f"target ceiling ({float(params['true_peak_dbtp']):.2f} dBTP)."
                    ),
                }
            )

        exported_str = None
        if validated_export is not None:
            self._copy_wav_atomically(cache_wav, validated_export)
            exported_str = str(validated_export)

        elapsed = round(time.perf_counter() - started, 3)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "completed",
            "path": str(fingerprint.path),
            "fingerprint": fingerprint.cache_key,
            "audio_stream": stream_idx,
            "profile": prof,
            "backend_requested": backend_req,
            "backend_used": backend_req,
            "parameters": dict(params),
            "applied_filters": applied_filters,
            "skipped_filters": skipped_filters,
            "loudnorm_mode": loudnorm_mode,
            "loudnorm_pass1": loudnorm_pass1,
            "loudnorm_pass2": loudnorm_pass2,
            "deepfilter_stats": deepfilter_stats,
            "output_wav_path": str(cache_wav),
            "exported_wav_path": exported_str,
            "davinci_resolve_ready": True,
            "pre_qa_summary": self._compact_qa(pre_qa),
            "post_qa_summary": self._compact_qa(post_qa),
            "warnings": warnings,
            "performance": {
                "elapsed_seconds": elapsed,
                "peak_rss_bytes": peak_rss_bytes,
                "cpu_threads": cpu_threads,
                "power_mode": power.effective_mode,
            },
            "cache_hit": False,
            "manifest_path": str(manifest_file),
        }
        atomic_write_json(manifest_file, payload)
        if progress:
            progress(100.0, "voice_enhance_complete")
        return payload

    @staticmethod
    def _copy_wav_atomically(source_wav: Path, target_wav: Path) -> None:
        target_wav.parent.mkdir(parents=True, exist_ok=True)
        temp_copy = target_wav.parent / f".tmp-{uuid.uuid4().hex[:12]}.wav"
        try:
            shutil.copy2(source_wav, temp_copy)
            replace_file(temp_copy, target_wav)
        finally:
            temp_copy.unlink(missing_ok=True)

    @staticmethod
    def _compact_qa(qa: Mapping[str, Any]) -> dict[str, Any]:
        metrics = qa.get("metrics") or {}
        stream = qa.get("stream_info") or {}
        return {
            "status": qa.get("status"),
            "duration_seconds": stream.get("duration_seconds"),
            "sample_rate": stream.get("sample_rate"),
            "channels": stream.get("channels"),
            "integrated_lufs": metrics.get("integrated_lufs"),
            "true_peak_dbtp": metrics.get("true_peak_dbtp"),
            "sample_peak_dbfs": metrics.get("sample_peak_dbfs"),
            "loudness_range_lu": metrics.get("loudness_range_lu"),
            "noise_floor_db": (metrics.get("noise_and_snr") or {}).get("noise_floor_db"),
            "estimated_snr_db": (metrics.get("noise_and_snr") or {}).get("estimated_snr_db"),
            "hum_detected": bool((metrics.get("mains_hum") or {}).get("detected", False)),
            "clipping_confirmed": bool((metrics.get("clipping") or {}).get("confirmed", False)),
            "phase_correlation_mean": (metrics.get("stereo") or {}).get("phase_correlation_mean"),
            "defect_count": len(qa.get("defects") or []),
            "warning_count": len(qa.get("warnings") or []),
        }

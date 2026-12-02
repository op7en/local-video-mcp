"""Optional standalone CLI adapter for DeepFilterNet3 (CPU-only, zero PyTorch).

Supports the official standalone Rust CLI binary from:
https://github.com/Rikorose/DeepFilterNet/releases
(e.g. ``deep-filter-0.5.6-x86_64-pc-windows-msvc.exe``).

When the binary is absent or fails, this module raises explicit errors and
never silently falls back to another denoising algorithm.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any
import uuid
import wave

import numpy as np

from .config import Settings
from .resources import check_resource_preflight
from .security import validate_source_path
from .subprocesses import SubprocessRunner


OFFICIAL_RELEASE_URL = "https://github.com/Rikorose/DeepFilterNet/releases"
EXPECTED_WINDOWS_BINARY = "deep-filter-0.5.6-x86_64-pc-windows-msvc.exe"
DEEPFILTER_SAMPLE_RATE = 48000
DEFAULT_ATTEN_LIM_DB = 18.0
DEFAULT_CHUNK_SECONDS = 60.0
DEFAULT_OVERLAP_SECONDS = 1.0


class DeepFilterNetError(RuntimeError):
    """Base error raised when DeepFilterNet3 CLI processing fails."""


class DeepFilterNetUnavailableError(DeepFilterNetError):
    """Raised when the official DeepFilterNet3 CLI binary is not installed."""


class DeepFilterNetCancelledError(DeepFilterNetError):
    """Raised when DeepFilterNet3 processing is cancelled cooperatively."""


@dataclass(frozen=True, slots=True)
class DeepFilterCapabilities:
    """Probed CLI capabilities of an installed DeepFilterNet3 executable."""

    available: bool
    binary_path: Path | None
    version: str | None
    atten_lim_flag: str | None
    compensate_delay_flag: str | None
    post_filter_flag: str | None
    output_dir_flag: str | None
    reason: str | None = None

    def to_dict(self, *, install_dir: Path) -> dict[str, Any]:
        return {
            "available": self.available,
            "binary_path": str(self.binary_path) if self.binary_path else None,
            "version": self.version,
            "supported_flags": {
                "atten_lim": self.atten_lim_flag,
                "compensate_delay": self.compensate_delay_flag,
                "post_filter": self.post_filter_flag,
                "output_dir": self.output_dir_flag,
            },
            "official_release_url": OFFICIAL_RELEASE_URL,
            "expected_windows_binary": EXPECTED_WINDOWS_BINARY,
            "install_directory": str(install_dir),
            "reason": self.reason,
        }


def deepfilter_install_dir(settings: Settings) -> Path:
    """Project-local directory where the standalone DeepFilterNet3 CLI may live."""

    return settings.cache_dir / "models" / "deepfilter"


def discover_deepfilter_binary(settings: Settings) -> Path | None:
    """Locate an installed standalone DeepFilterNet3 CLI executable safely."""

    # 1. Explicit environment override (must not be a UNC/device path).
    explicit = (settings.deepfilter_bin or "").strip()
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return validate_source_path(candidate, must_be_file=True)
        found = shutil.which(explicit)
        if found:
            return validate_source_path(Path(found), must_be_file=True)
        return None

    # 2. Project-local models/deepfilter/ directory.
    local_dir = deepfilter_install_dir(settings)
    if local_dir.is_dir():
        preferred_names = (
            ("deep-filter.exe", EXPECTED_WINDOWS_BINARY)
            if os.name == "nt"
            else ("deep-filter",)
        )
        for name in preferred_names:
            candidate = local_dir / name
            if candidate.is_file():
                return validate_source_path(candidate, must_be_file=True)
        pattern = "deep-filter*.exe" if os.name == "nt" else "deep-filter*"
        for candidate in sorted(local_dir.glob(pattern)):
            if candidate.is_file():
                return validate_source_path(candidate, must_be_file=True)

    # 3. System PATH.
    for name in ("deep-filter.exe", "deep-filter") if os.name == "nt" else ("deep-filter",):
        found = shutil.which(name)
        if found:
            return validate_source_path(Path(found), must_be_file=True)
    return None


def probe_deepfilter_cli(
    settings: Settings,
    runner: SubprocessRunner | None = None,
) -> DeepFilterCapabilities:
    """Verify binary existence, version, and supported CLI flags."""

    binary = discover_deepfilter_binary(settings)
    if binary is None:
        return DeepFilterCapabilities(
            available=False,
            binary_path=None,
            version=None,
            atten_lim_flag=None,
            compensate_delay_flag=None,
            post_filter_flag=None,
            output_dir_flag=None,
            reason=(
                "Standalone deep-filter CLI binary not found. Place the official "
                f"release ({EXPECTED_WINDOWS_BINARY}) in {deepfilter_install_dir(settings)} "
                "or set VIDEO_MCP_DEEPFILTER_BIN."
            ),
        )

    proc_runner = runner or SubprocessRunner(
        terminate_grace_seconds=settings.job_cancel_grace_seconds,
        max_output_bytes=settings.max_subprocess_output_bytes,
    )
    ver_res = proc_runner.run([str(binary), "--version"], timeout_seconds=10.0)
    if ver_res.timed_out or ver_res.returncode != 0:
        detail = (ver_res.stderr or ver_res.stdout or "").strip()[:300]
        return DeepFilterCapabilities(
            available=False,
            binary_path=binary,
            version=None,
            atten_lim_flag=None,
            compensate_delay_flag=None,
            post_filter_flag=None,
            output_dir_flag=None,
            reason=f"deep-filter --version failed (rc={ver_res.returncode}): {detail}",
        )
    version_text = (ver_res.stdout or ver_res.stderr or "").strip().splitlines()[0].strip()

    help_res = proc_runner.run([str(binary), "--help"], timeout_seconds=10.0)
    help_text = f"{help_res.stdout}\n{help_res.stderr}"

    atten_lim_flag: str | None = None
    if "--atten-lim-db" in help_text:
        atten_lim_flag = "--atten-lim-db"
    elif "--atten-lim" in help_text:
        atten_lim_flag = "--atten-lim"
    elif "-a," in help_text or " -a " in help_text:
        atten_lim_flag = "-a"

    compensate_delay_flag: str | None = None
    if "--compensate-delay" in help_text:
        compensate_delay_flag = "--compensate-delay"
    elif "-D," in help_text or " -D " in help_text:
        compensate_delay_flag = "-D"

    post_filter_flag: str | None = "--pf" if "--pf" in help_text else None

    output_dir_flag: str | None = None
    if "--output-dir" in help_text:
        output_dir_flag = "--output-dir"
    elif "-o," in help_text or " -o " in help_text:
        output_dir_flag = "-o"

    return DeepFilterCapabilities(
        available=True,
        binary_path=binary,
        version=version_text,
        atten_lim_flag=atten_lim_flag,
        compensate_delay_flag=compensate_delay_flag,
        post_filter_flag=post_filter_flag,
        output_dir_flag=output_dir_flag,
        reason=None,
    )


def _read_pcm16_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Read a PCM 16-bit WAV into float32 array of shape (frames, channels)."""

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise DeepFilterNetError(
            f"Expected 16-bit PCM WAV for DeepFilterNet3 chunking, got {sampwidth * 8}-bit"
        )
    if n_frames == 0:
        return np.zeros((0, channels), dtype=np.float32), sample_rate, channels
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, channels), sample_rate, channels


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a float32 array of shape (frames, channels) to a PCM 16-bit WAV."""

    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    channels = int(samples.shape[1]) if samples.ndim == 2 else 1
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def stitch_overlapping_chunks(
    chunks: list[tuple[int, np.ndarray]],
    *,
    total_frames: int,
    channels: int,
    overlap_frames: int,
) -> np.ndarray:
    """Overlap-add chunks with linear crossfade preserving exact total_frames."""

    output = np.zeros((total_frames, channels), dtype=np.float32)
    if total_frames == 0 or not chunks:
        return output

    for idx, (start_frame, chunk_data) in enumerate(chunks):
        end_frame = min(total_frames, start_frame + chunk_data.shape[0])
        usable_len = end_frame - start_frame
        if usable_len <= 0:
            continue
        segment = chunk_data[:usable_len]

        if idx == 0 or overlap_frames <= 0:
            output[start_frame:end_frame] = segment
            continue

        fade_len = min(overlap_frames, usable_len)
        if fade_len > 0:
            fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, None]
            fade_out = 1.0 - fade_in
            output[start_frame : start_frame + fade_len] = (
                output[start_frame : start_frame + fade_len] * fade_out
                + segment[:fade_len] * fade_in
            )
        if usable_len > fade_len:
            output[start_frame + fade_len : end_frame] = segment[fade_len:]

    return output


class DeepFilterNet3Adapter:
    """Bounded, cancellable CPU adapter for the official DeepFilterNet3 CLI."""

    def __init__(
        self,
        settings: Settings,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.settings = settings
        self.runner = runner or SubprocessRunner(
            terminate_grace_seconds=settings.job_cancel_grace_seconds,
            max_output_bytes=settings.max_subprocess_output_bytes,
        )

    def diagnostics(self) -> dict[str, Any]:
        caps = probe_deepfilter_cli(self.settings, self.runner)
        return caps.to_dict(install_dir=deepfilter_install_dir(self.settings))

    def denoise_wav(
        self,
        input_wav: Path,
        output_wav: Path,
        *,
        temp_root: Path,
        atten_lim_db: float = DEFAULT_ATTEN_LIM_DB,
        post_filter: bool = False,
        compensate_delay: bool = True,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Denoise a 48 kHz PCM16 WAV using DeepFilterNet3 CLI with bounded chunking."""

        atten = float(atten_lim_db)
        if not math.isfinite(atten) or atten < 0.0 or atten > 100.0:
            raise ValueError("atten_lim_db must be finite and between 0 and 100")

        caps = probe_deepfilter_cli(self.settings, self.runner)
        if not caps.available or caps.binary_path is None:
            raise DeepFilterNetUnavailableError(
                caps.reason or "DeepFilterNet3 CLI binary is unavailable"
            )

        check_resource_preflight(
            temp_root,
            min_free_ram_mb=self.settings.min_free_ram_mb,
            min_free_disk_mb=self.settings.min_free_disk_mb,
        )

        samples, sample_rate, channels = _read_pcm16_wav(input_wav)
        if sample_rate != DEEPFILTER_SAMPLE_RATE:
            raise DeepFilterNetError(
                f"DeepFilterNet3 requires {DEEPFILTER_SAMPLE_RATE} Hz WAV input, got {sample_rate} Hz"
            )
        total_frames = int(samples.shape[0])
        if total_frames == 0:
            _write_pcm16_wav(output_wav, samples, sample_rate)
            return {
                "backend": "deepfilternet3",
                "binary_path": str(caps.binary_path),
                "version": caps.version,
                "atten_lim_db": atten,
                "chunks_processed": 0,
                "input_frames": 0,
                "output_frames": 0,
                "raw_sample_delta": 0,
                "elapsed_seconds": 0.0,
                "peak_rss_bytes": 0,
            }

        chunk_frames = max(sample_rate * 2, int(round(float(chunk_seconds) * sample_rate)))
        overlap_frames = min(
            chunk_frames // 4,
            max(0, int(round(float(overlap_seconds) * sample_rate))),
        )
        step_frames = max(1, chunk_frames - overlap_frames)

        # Build chunk ranges covering [0, total_frames).
        ranges: list[tuple[int, int]] = []
        cursor = 0
        while cursor < total_frames:
            end = min(total_frames, cursor + chunk_frames)
            ranges.append((cursor, end))
            if end >= total_frames:
                break
            cursor += step_frames

        work_dir = temp_root / f"df3-{uuid.uuid4().hex[:12]}"
        in_dir = work_dir / "in"
        out_dir = work_dir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        peak_rss_bytes = 0
        raw_sample_delta_total = 0
        processed_chunks: list[tuple[int, np.ndarray]] = []

        try:
            for idx, (start_frame, end_frame) in enumerate(ranges):
                if cancel_requested and cancel_requested():
                    raise DeepFilterNetCancelledError("DeepFilterNet3 cancelled")

                expected_len = end_frame - start_frame
                chunk_in = in_dir / f"chunk-{idx:04d}.wav"
                _write_pcm16_wav(chunk_in, samples[start_frame:end_frame], sample_rate)

                command = [str(caps.binary_path)]
                if compensate_delay and caps.compensate_delay_flag:
                    command.append(caps.compensate_delay_flag)
                if post_filter and caps.post_filter_flag:
                    command.append(caps.post_filter_flag)
                if caps.atten_lim_flag:
                    command.extend([caps.atten_lim_flag, f"{atten:.1f}"])
                if caps.output_dir_flag:
                    command.extend([caps.output_dir_flag, str(out_dir)])
                command.append(str(chunk_in))

                timeout = max(30.0, (expected_len / float(sample_rate)) * 4.0 + 30.0)
                result = self.runner.run(
                    command,
                    cwd=work_dir,
                    timeout_seconds=timeout,
                    cancel_requested=cancel_requested,
                )
                peak_rss_bytes = max(peak_rss_bytes, int(result.peak_rss_bytes or 0))
                if result.cancelled:
                    raise DeepFilterNetCancelledError("DeepFilterNet3 cancelled during chunk")
                if result.timed_out:
                    raise DeepFilterNetError(
                        f"DeepFilterNet3 timed out on chunk {idx + 1}/{len(ranges)}"
                    )
                if result.returncode != 0:
                    detail = (result.stderr or result.stdout or "").strip()[:400]
                    raise DeepFilterNetError(
                        f"DeepFilterNet3 failed on chunk {idx + 1}/{len(ranges)} "
                        f"(rc={result.returncode}): {detail}"
                    )

                chunk_out = out_dir / chunk_in.name
                if not chunk_out.is_file():
                    candidates = list(out_dir.glob(f"{chunk_in.stem}*.wav"))
                    if not candidates:
                        raise DeepFilterNetError(
                            f"DeepFilterNet3 produced no output WAV for chunk {idx + 1}"
                        )
                    chunk_out = candidates[0]

                out_samples, out_sr, out_ch = _read_pcm16_wav(chunk_out)
                if out_sr != sample_rate or out_ch != channels:
                    raise DeepFilterNetError(
                        f"DeepFilterNet3 changed format ({out_sr}Hz/{out_ch}ch vs {sample_rate}Hz/{channels}ch)"
                    )
                raw_sample_delta_total += int(out_samples.shape[0]) - expected_len
                # Normalize exact chunk length so overlap-add preserves frame count.
                if out_samples.shape[0] < expected_len:
                    pad = np.zeros((expected_len - out_samples.shape[0], channels), dtype=np.float32)
                    out_samples = np.vstack([out_samples, pad])
                elif out_samples.shape[0] > expected_len:
                    out_samples = out_samples[:expected_len]

                processed_chunks.append((start_frame, out_samples))
                # Free per-chunk files immediately to keep disk footprint bounded.
                chunk_in.unlink(missing_ok=True)
                chunk_out.unlink(missing_ok=True)

                if progress:
                    progress((idx + 1) / float(len(ranges)))

            stitched = stitch_overlapping_chunks(
                processed_chunks,
                total_frames=total_frames,
                channels=channels,
                overlap_frames=overlap_frames,
            )
            _write_pcm16_wav(output_wav, stitched, sample_rate)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        elapsed = round(time.perf_counter() - started, 3)
        return {
            "backend": "deepfilternet3",
            "binary_path": str(caps.binary_path),
            "version": caps.version,
            "atten_lim_db": atten,
            "post_filter": bool(post_filter),
            "compensate_delay": bool(compensate_delay and caps.compensate_delay_flag),
            "chunks_processed": len(ranges),
            "overlap_seconds": round(overlap_frames / float(sample_rate), 3),
            "input_frames": total_frames,
            "output_frames": total_frames,
            "raw_sample_delta": raw_sample_delta_total,
            "elapsed_seconds": elapsed,
            "peak_rss_bytes": peak_rss_bytes,
        }

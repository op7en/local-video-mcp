"""Synthetic tests for Stage P3: Voice Enhancement, DeepFilterNet3 adapter, A/B comparison, and MCP tools."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import wave

import numpy as np
import pytest

from video_mcp import app
from video_mcp.audio_compare import AudioVersionComparator
from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
from video_mcp.deepfilter import (
    DeepFilterNet3Adapter,
    DeepFilterNetError,
    DeepFilterNetUnavailableError,
    stitch_overlapping_chunks,
)
from video_mcp.jobs import JobManager
from video_mcp.voice_enhance import (
    VoiceEnhanceCancelledError,
    VoiceEnhancer,
    resolve_enhancement_params,
)


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *args], check=True)


def _gen_audio(path: Path, expr: str, extra: list[str] | None = None) -> Path:
    args = ["-f", "lavfi", "-i", expr]
    if extra:
        args.extend(extra)
    args.append(str(path))
    _ffmpeg(args)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_env(tmp_path: Path, extra_env: dict[str, str] | None = None) -> tuple[Settings, CacheLayout]:
    env = {"VIDEO_MCP_ALLOWED_ROOTS": str(tmp_path)}
    if extra_env:
        env.update(extra_env)
    settings = Settings.from_env(project_root=tmp_path, env=env)
    layout = CacheLayout.from_settings(settings)
    return settings, layout


def _wait_job_done(manager: JobManager, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.get_status(job_id)
        if status.get("status") in {"completed", "completed_with_errors", "failed", "cancelled"}:
            return status
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_loudness_normalization_true_peak_and_original_immutability(tmp_path: Path) -> None:
    settings, layout = _make_env(tmp_path)
    enhancer = VoiceEnhancer(settings, layout)

    # Quiet -26 LUFS voice-like tone (440 Hz + 880 Hz)
    src = _gen_audio(
        tmp_path / "quiet_voice.wav",
        "aevalsrc=0.05*(sin(2*PI*440*t)+0.4*sin(2*PI*880*t))|0.05*(sin(2*PI*440*t)+0.4*sin(2*PI*880*t)):s=48000:d=4",
    )
    orig_hash = _sha256(src)
    orig_mtime = src.stat().st_mtime_ns

    res_vo = enhancer.enhance(src, profile="voiceover")
    assert res_vo["status"] == "completed"
    assert res_vo["backend_used"] == "ffmpeg_afftdn"
    assert res_vo["davinci_resolve_ready"] is True
    assert res_vo["loudnorm_mode"] in {"linear", "dynamic_fallback"}
    post = res_vo["post_qa_summary"]
    assert post["integrated_lufs"] == pytest.approx(-16.0, abs=1.0)
    assert post["true_peak_dbtp"] <= -1.2
    assert post["sample_rate"] == 48000
    assert post["duration_seconds"] == pytest.approx(4.0, abs=0.05)

    # Verify original file was never modified.
    assert _sha256(src) == orig_hash
    assert src.stat().st_mtime_ns == orig_mtime

    # Verify youtube profile targets -14 LUFS and -1.0 dBTP.
    res_yt = enhancer.enhance(src, profile="youtube")
    assert res_yt["post_qa_summary"]["integrated_lufs"] == pytest.approx(-14.0, abs=1.0)
    assert res_yt["post_qa_summary"]["true_peak_dbtp"] <= -0.7

    # Verify custom parameter validation rejects unsafe bounds.
    with pytest.raises(ValueError):
        resolve_enhancement_params("custom", {"target_lufs": -2.0})
    with pytest.raises(ValueError):
        resolve_enhancement_params("custom", {"afftdn_nr_db": 50.0})


def test_stationary_noise_and_hum_suppression_vs_clean_signal_preservation(tmp_path: Path) -> None:
    settings, layout = _make_env(tmp_path)
    enhancer = VoiceEnhancer(settings, layout)
    comparator = AudioVersionComparator(settings, layout)

    # 1. Noisy + 50 Hz hum signal
    noisy = tmp_path / "noisy_hum.wav"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=d=5:c=white:r=48000:a=0.015",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=(0.01*sin(2*PI*50*t)+0.005*sin(2*PI*100*t))+(between(t\,0\,1.5)+between(t\,3.5\,5))*0.25*sin(2*PI*440*t):s=48000:d=5",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:normalize=0[out]",
            "-map",
            "[out]",
            str(noisy),
        ]
    )
    res_noisy = enhancer.enhance(
        noisy,
        profile="custom",
        custom_params={"compress": False, "afftdn_nr_db": 10.0},
    )
    applied_names = {f["filter"] for f in res_noisy["applied_filters"]}
    assert "hum_notch" in applied_names
    assert "afftdn" in applied_names
    assert res_noisy["post_qa_summary"]["hum_detected"] is False
    # SNR proxy should improve after hum notch + afftdn.
    pre_snr = res_noisy["pre_qa_summary"]["estimated_snr_db"]
    post_snr = res_noisy["post_qa_summary"]["estimated_snr_db"]
    assert pre_snr is not None and post_snr is not None
    assert post_snr > pre_snr

    # 2. Clean signal without hum or broadband noise: must skip hum_notch and afftdn!
    clean = _gen_audio(
        tmp_path / "clean_studio.wav",
        r"aevalsrc=between(t\,0\,1.5)*0.15*sin(2*PI*440*t)+between(t\,3.5\,5)*0.15*sin(2*PI*440*t):s=48000:d=5",
    )
    res_clean = enhancer.enhance(clean, profile="light")
    skipped_names = {f["filter"] for f in res_clean["skipped_filters"]}
    assert "hum_notch" in skipped_names
    assert "afftdn" in skipped_names
    assert "acompressor" in skipped_names
    ab = comparator.compare(
        clean,
        res_clean["output_wav_path"],
        allow_processed_cache_artifact=True,
    )
    mid_delta = ab["spectral_comparison"]["bands_db_delta"]["mid_voice_250_2000hz"]
    assert mid_delta is not None and abs(mid_delta) <= 2.0


def test_chunk_stitching_preserves_exact_samples_and_smooth_seams() -> None:
    sr = 48000
    total_frames = sr * 3  # 3 seconds
    t = np.arange(total_frames, dtype=np.float32) / float(sr)
    sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t))[:, None]

    # Split into 3 overlapping chunks (1.2s each, 0.2s overlap)
    chunk_len = int(1.2 * sr)
    overlap = int(0.2 * sr)
    step = chunk_len - overlap
    chunks: list[tuple[int, np.ndarray]] = []
    pos = 0
    while pos < total_frames:
        end = min(total_frames, pos + chunk_len)
        chunks.append((pos, sine[pos:end].copy()))
        if end >= total_frames:
            break
        pos += step

    stitched = stitch_overlapping_chunks(
        chunks,
        total_frames=total_frames,
        channels=1,
        overlap_frames=overlap,
    )
    assert stitched.shape == sine.shape
    max_err = float(np.max(np.abs(stitched - sine)))
    assert max_err < 1e-5


def test_deepfilternet3_unavailable_no_silent_fallback_and_fake_cli_chunking(tmp_path: Path) -> None:
    # 1. Missing binary raises explicitly and NEVER falls back to afftdn.
    settings_missing, layout_missing = _make_env(
        tmp_path,
        {"VIDEO_MCP_DEEPFILTER_BIN": str(tmp_path / "does_not_exist.exe")},
    )
    enhancer_missing = VoiceEnhancer(settings_missing, layout_missing)
    src = _gen_audio(tmp_path / "voice.wav", "aevalsrc=0.1*sin(2*PI*440*t):s=48000:d=5")
    with pytest.raises(DeepFilterNetUnavailableError):
        enhancer_missing.enhance(src, backend="deepfilternet3")

    # 2. Fake CLI batch wrapper exercising version/help probe, chunking, exact sample preservation, and error handling.
    fake_py = tmp_path / "fake_df3.py"
    fake_py.write_text(
        """import argparse, shutil, sys
from pathlib import Path
if "--version" in sys.argv:
    print("deep-filter 0.5.6")
    sys.exit(0)
if "--help" in sys.argv:
    print("Usage: deep-filter [OPTIONS] <FILES>...\\n  -D, --compensate-delay\\n  --atten-lim <DB>\\n  --pf\\n  -o, --output-dir <DIR>")
    sys.exit(0)
if "--fail-mode" in sys.argv:
    sys.stderr.write("simulated deep-filter failure\\n")
    sys.exit(1)
out_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1])
in_file = Path(sys.argv[-1])
shutil.copy2(in_file, out_dir / in_file.name)
""",
        encoding="utf-8",
    )
    fake_cmd = tmp_path / "deep-filter.cmd"
    fake_cmd.write_text(
        f'@chcp 65001 >nul\r\n@"{sys.executable}" "{fake_py}" %*\r\n',
        encoding="utf-8",
    )

    settings_ok, _ = _make_env(tmp_path, {"VIDEO_MCP_DEEPFILTER_BIN": str(fake_cmd)})
    adapter = DeepFilterNet3Adapter(settings_ok)
    diag = adapter.diagnostics()
    assert diag["available"] is True
    assert "0.5.6" in (diag["version"] or "")
    assert diag["supported_flags"]["atten_lim"] == "--atten-lim"
    assert diag["supported_flags"]["compensate_delay"] == "--compensate-delay"

    out_wav = tmp_path / "df3_out.wav"
    stats = adapter.denoise_wav(
        src,
        out_wav,
        temp_root=tmp_path,
        atten_lim_db=15.0,
        chunk_seconds=2.0,
        overlap_seconds=0.5,
    )
    assert stats["backend"] == "deepfilternet3"
    assert stats["chunks_processed"] == 3
    assert stats["input_frames"] == stats["output_frames"] == 48000 * 5
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnframes() == 48000 * 5

    # 3. Failing CLI must raise DeepFilterNetError (no silent fallback).
    bad_cmd = tmp_path / "deep-filter-bad.cmd"
    bad_cmd.write_text(
        f'@if "%1"=="--version" (echo deep-filter 0.5.6 & exit /b 0)\r\n'
        f'@if "%1"=="--help" (echo --atten-lim --output-dir & exit /b 0)\r\n'
        f'@echo simulated crash 1>&2 & exit /b 1\r\n',
        encoding="utf-8",
    )
    settings_bad, _ = _make_env(tmp_path, {"VIDEO_MCP_DEEPFILTER_BIN": str(bad_cmd)})
    with pytest.raises(DeepFilterNetError):
        DeepFilterNet3Adapter(settings_bad).denoise_wav(src, tmp_path / "bad.wav", temp_root=tmp_path)


def test_pure_silence_and_cancellation(tmp_path: Path) -> None:
    settings, layout = _make_env(tmp_path)
    enhancer = VoiceEnhancer(settings, layout)

    sil = _gen_audio(tmp_path / "silence.wav", "anullsrc=r=48000:cl=stereo:d=2")
    res = enhancer.enhance(sil, profile="voiceover")
    assert res["status"] == "silence_only"
    assert res["loudnorm_mode"] == "skipped_silence"
    assert Path(res["output_wav_path"]).is_file()
    assert any(w["code"] == "silence_only_bypass" for w in res["warnings"])

    with pytest.raises(VoiceEnhanceCancelledError):
        enhancer.enhance(sil, force=True, cancel_requested=lambda: True)


def test_ab_comparison_detects_time_shift_and_includes_disclaimer(tmp_path: Path) -> None:
    settings, layout = _make_env(tmp_path)
    comparator = AudioVersionComparator(settings, layout)

    # Pulse burst at 0.5s in original, shifted by +20 ms (0.52s) in delayed version.
    orig = _gen_audio(
        tmp_path / "orig_pulse.wav",
        r"aevalsrc=between(t\,0.5\,1.5)*0.25*sin(2*PI*600*t):s=48000:d=3",
    )
    delayed = tmp_path / "delayed_pulse.wav"
    _ffmpeg(
        [
            "-i",
            str(orig),
            "-af",
            "adelay=20|20",
            "-t",
            "3",
            str(delayed),
        ]
    )
    cmp_res = comparator.compare(orig, delayed)
    assert cmp_res["alignment"]["lag_ms"] == pytest.approx(20.0, abs=3.0)
    assert any(ind["code"] == "time_shift_detected" for ind in cmp_res["artifact_indicators"])
    assert "do not prove subjective" in cmp_res["methodology_disclaimer"]


def test_mcp_p3_tools_security_overwrite_policy_and_quality_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed_dir = tmp_path / "allowed"
    forbidden_dir = tmp_path / "forbidden"
    allowed_dir.mkdir()
    forbidden_dir.mkdir()

    src = _gen_audio(
        allowed_dir / "voice_take.wav",
        "aevalsrc=0.06*sin(2*PI*440*t)|0.06*sin(2*PI*440*t):s=48000:d=3",
    )
    outside = _gen_audio(
        forbidden_dir / "outside.wav",
        "aevalsrc=0.1*sin(2*PI*440*t):s=48000:d=2",
    )
    export_ok = allowed_dir / "davinci_export.wav"
    export_outside = forbidden_dir / "evil.wav"

    monkeypatch.setenv("VIDEO_MCP_ALLOWED_ROOTS", str(allowed_dir))
    monkeypatch.setenv("VIDEO_MCP_REQUIRE_ALLOWED_ROOTS", "1")
    app.shutdown_runtime()
    runtime = app.Runtime(project_root=tmp_path)
    monkeypatch.setattr(app, "_runtime", runtime)
    try:
        # 1. Path security on input and output paths.
        assert "error" in app.start_voice_enhance(str(outside))
        assert "error" in app.get_voice_enhancement(str(outside))
        assert "error" in app.compare_audio_versions(str(outside))
        assert "error" in app.start_voice_enhance(str(src), export_wav_path=str(export_outside))
        # Must refuse overwriting original source file.
        assert "error" in app.start_voice_enhance(str(src), export_wav_path=str(src), overwrite=True)

        # 2. get_voice_enhancement before running reports not_ready.
        before = app.get_voice_enhancement(str(src), profile="voiceover")
        assert before["ready"] is False

        # 3. Background start_voice_enhance with DaVinci Resolve WAV export.
        started = app.start_voice_enhance(
            str(src),
            profile="voiceover",
            export_wav_path=str(export_ok),
        )
        assert started["status"] in {"queued", "running", "completed"}
        done = _wait_job_done(runtime.jobs, started["job_id"])
        assert done["status"] == "completed", done.get("error")
        assert export_ok.is_file()

        # Must refuse overwriting existing export when overwrite=False.
        assert "error" in app.start_voice_enhance(
            str(src),
            profile="voiceover",
            export_wav_path=str(export_ok),
            overwrite=False,
        )

        # 4. get_voice_enhancement returns persisted parameters and post-QA.
        enh = app.get_voice_enhancement(str(src), profile="voiceover")
        assert enh["ready"] is True
        assert enh["backend_used"] == "ffmpeg_afftdn"
        assert enh["exported_wav_path"] == str(export_ok.resolve())

        # 5. compare_audio_versions automatically compares against cached enhanced WAV.
        ab = app.compare_audio_versions(str(src), profile="voiceover")
        assert "metrics_comparison" in ab
        assert ab["metrics_comparison"]["integrated_lufs"]["processed"] == pytest.approx(-16.0, abs=1.0)

        # 6. get_video_quality_report includes voice_enhancements.
        qrep = app.get_video_quality_report(str(src))
        assert len(qrep["voice_enhancements"]) == 1
        assert qrep["voice_enhancements"][0]["profile"] == "voiceover"

        # 7. get_video_mcp_status includes DeepFilterNet3 diagnostics.
        status = app.get_video_mcp_status()
        assert "deepfilternet3" in status
        assert "official_release_url" in status["deepfilternet3"]
    finally:
        app.shutdown_runtime()

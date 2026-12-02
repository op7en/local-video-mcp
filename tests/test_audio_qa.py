"""Synthetic acoustic tests for Stage P2 Audio QA engine and 4 new MCP tools."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any

import pytest

from video_mcp import app
from video_mcp.audio_qa import (
    AudioQAAnalyzer,
    AudioQACancelledError,
    AudioQAError,
    audio_qa_cache_path,
)
from video_mcp.cache import CacheLayout, atomic_write_json
from video_mcp.config import Settings
from video_mcp.jobs import JobManager


def _ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", *args]
    subprocess.run(cmd, check=True)


def _gen_audio(path: Path, expr: str, extra: list[str] | None = None) -> Path:
    args = ["-f", "lavfi", "-i", expr]
    if extra:
        args.extend(extra)
    args.append(str(path))
    _ffmpeg(args)
    return path


def _make_qa(tmp_path: Path) -> tuple[Settings, CacheLayout, AudioQAAnalyzer]:
    settings = Settings.from_env(
        project_root=tmp_path,
        env={"VIDEO_MCP_ALLOWED_ROOTS": str(tmp_path)},
    )
    layout = CacheLayout.from_settings(settings)
    return settings, layout, AudioQAAnalyzer(settings, layout)


def _wait_job_done(manager: JobManager, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.get_status(job_id)
        if status.get("status") in {"completed", "completed_with_errors", "failed", "cancelled"}:
            return status
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_reference_lufs_true_peak_and_mono_handling(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)
    # 1 kHz stereo sine at -23 dBFS peak (amp=0.07079458 -> ITU-R BS.1770-4 stereo I = -23.0 LUFS).
    stereo_ref = _gen_audio(
        tmp_path / "ref_stereo.wav",
        "aevalsrc=0.07079458*sin(2*PI*1000*t)|0.07079458*sin(2*PI*1000*t):s=48000:d=4",
    )
    report = qa.analyze(stereo_ref, target_profile="ebu_r128")
    assert report["status"] == "complete"
    assert report["schema_version"] == 1
    metrics = report["metrics"]
    assert metrics["integrated_lufs"] == pytest.approx(-23.0, abs=0.25)
    assert metrics["sample_peak_dbfs"] == pytest.approx(-23.0, abs=0.25)
    assert metrics["true_peak_dbtp"] == pytest.approx(-23.0, abs=0.25)
    assert metrics["momentary_max_lufs"] == pytest.approx(-23.0, abs=0.3)
    assert metrics["short_term_max_lufs"] == pytest.approx(-23.0, abs=0.3)
    assert report["target_evaluation"]["meets_loudness_target"] is True
    assert report["target_evaluation"]["meets_true_peak_target"] is True
    assert report["defects"] == []
    assert metrics["mains_hum"]["detected"] is False
    assert metrics["stereo"]["mono"] is False
    assert metrics["stereo"]["phase_correlation_mean"] == pytest.approx(1.0, abs=0.05)

    # Second call hits cache cleanly.
    cached = qa.analyze(stereo_ref, target_profile="ebu_r128")
    assert cached["cache_hit"] is True

    # Mono input must not fail on aphasemeter and must report mono=True.
    mono_ref = _gen_audio(
        tmp_path / "ref_mono.wav",
        "aevalsrc=0.1*sin(2*PI*1000*t):s=48000:d=2",
    )
    mono_report = qa.analyze(mono_ref)
    assert mono_report["metrics"]["stereo"]["mono"] is True
    assert mono_report["metrics"]["stereo"]["phase_correlation_mean"] is None
    assert mono_report["metrics"]["stereo"]["channel_imbalance_db"] is None


def test_intersample_true_peak_exceeds_sample_peak(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)
    # 12 kHz sine at 48 kHz with phase pi/4: sample values hit +/- 0.707 (-3.01 dBFS),
    # while true continuous peak hits 1.0 (0.0 dBTP).
    isp = _gen_audio(
        tmp_path / "isp.wav",
        "aevalsrc=0.98*sin(2*PI*12000*t+PI/4):s=48000:d=2",
    )
    report = qa.analyze(isp, target_profile="youtube")
    metrics = report["metrics"]
    assert metrics["true_peak_dbtp"] > metrics["sample_peak_dbfs"] + 2.0
    assert metrics["true_peak_dbtp"] > -0.5
    assert report["target_evaluation"]["meets_true_peak_target"] is False


def test_digital_clipping_detected_with_accurate_timestamps(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)
    # Clean -18 dBFS during 0..2s and 4..6s; hard clipped during 2..4s.
    clip_wav = _gen_audio(
        tmp_path / "clip_window.wav",
        r"aevalsrc=(between(t\,2\,4)*2.5+(1-between(t\,2\,4))*0.12)*sin(2*PI*1000*t):s=48000:d=6",
    )
    report = qa.analyze(clip_wav)
    assert report["metrics"]["clipping"]["confirmed"] is True
    clip_defects = [d for d in report["defects"] if d["code"] == "digital_clipping"]
    assert clip_defects
    for defect in clip_defects:
        assert defect["confidence"] == "confirmed"
        assert 1.5 <= defect["start_seconds"] <= 4.1
        assert defect["end_seconds"] <= 4.5


def test_mains_hum_50hz_and_60hz_detected_and_clean_100hz_no_false_positive(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)

    hum50 = _gen_audio(
        tmp_path / "hum50.wav",
        r"aevalsrc=(0.008*sin(2*PI*50*t)+0.004*sin(2*PI*100*t)+0.002*sin(2*PI*150*t))"
        r"+(between(t\,0\,1.2)*0.25*sin(2*PI*440*t)):s=48000:d=4",
    )
    r50 = qa.analyze(hum50)
    assert r50["metrics"]["mains_hum"]["detected"] is True
    assert r50["metrics"]["mains_hum"]["frequency_hz"] == 50
    assert 100 in r50["metrics"]["mains_hum"]["harmonics_detected_hz"]
    assert any(d["code"] == "mains_hum" for d in r50["defects"])

    hum60 = _gen_audio(
        tmp_path / "hum60.wav",
        r"aevalsrc=(0.008*sin(2*PI*60*t)+0.004*sin(2*PI*120*t)+0.002*sin(2*PI*180*t))"
        r"+(between(t\,0\,1.2)*0.25*sin(2*PI*440*t)):s=48000:d=4",
    )
    r60 = qa.analyze(hum60)
    assert r60["metrics"]["mains_hum"]["detected"] is True
    assert r60["metrics"]["mains_hum"]["frequency_hz"] == 60
    assert 120 in r60["metrics"]["mains_hum"]["harmonics_detected_hz"]

    # Clean 100 Hz tone + silent pauses must NOT false-positive as 50 Hz hum.
    clean_100 = _gen_audio(
        tmp_path / "clean_100hz.wav",
        r"aevalsrc=between(t\,0\,1.2)*0.25*sin(2*PI*100*t):s=48000:d=4",
    )
    r_clean = qa.analyze(clean_100)
    assert r_clean["metrics"]["mains_hum"]["detected"] is False
    assert not any(d["code"] == "mains_hum" for d in r_clean["defects"])


def test_background_noise_and_snr_estimation_with_limitations(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)
    # Active 440 Hz signal (~ -15 dBFS) during 0..2s and 4..6s + continuous -42 dB noise floor.
    noisy = tmp_path / "noisy.wav"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=d=6:c=white:r=48000:a=0.01",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=(between(t\,0\,2)+between(t\,4\,6))*0.25*sin(2*PI*440*t):s=48000:d=6",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:normalize=0[out]",
            "-map",
            "[out]",
            str(noisy),
        ]
    )
    report = qa.analyze(noisy)
    snr = report["metrics"]["noise_and_snr"]
    assert snr["method"] == "energy_percentile_proxy"
    assert isinstance(snr["limitations"], list) and len(snr["limitations"]) >= 1
    assert snr["noise_floor_db"] is not None
    assert snr["estimated_snr_db"] is not None
    assert 15.0 <= snr["estimated_snr_db"] <= 35.0


def test_phase_inversion_and_channel_imbalance(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)

    inv = _gen_audio(
        tmp_path / "phase_inv.wav",
        "aevalsrc=0.2*sin(2*PI*440*t)|-0.2*sin(2*PI*440*t):s=48000:d=2",
    )
    r_inv = qa.analyze(inv)
    assert r_inv["metrics"]["stereo"]["phase_correlation_mean"] <= -0.9
    assert any(d["code"] == "phase_inversion" for d in r_inv["defects"])

    imb = _gen_audio(
        tmp_path / "imbalance.wav",
        "aevalsrc=0.3*sin(2*PI*440*t)|0.005*sin(2*PI*440*t):s=48000:d=2",
    )
    r_imb = qa.analyze(imb)
    assert r_imb["metrics"]["stereo"]["channel_imbalance_db"] >= 25.0
    assert any(d["code"] == "severe_channel_imbalance" for d in r_imb["defects"])


def test_loudness_jump_and_long_pause_timestamp_accuracy(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)
    # 0..2s quiet active (-30 dBFS), 2..4s loud active (-10 dBFS -> +20 dB jump at 2s),
    # 4..6s silence (2.0s long pause), 6..7s active again.
    jump_wav = _gen_audio(
        tmp_path / "jump_pause.wav",
        r"aevalsrc=(between(t\,0\,2)*0.03+between(t\,2\,4)*0.30+between(t\,6\,7)*0.15)*sin(2*PI*440*t):s=48000:d=7",
    )
    report = qa.analyze(jump_wav, long_pause_seconds=1.5)
    jumps = report["loudness_jumps"]
    assert any(1.5 <= j["timestamp_seconds"] <= 2.5 and j["delta_db"] >= 12.0 for j in jumps)
    pauses = report["low_energy_pauses"]
    assert pauses["method"] == "ffmpeg_silencedetect_energy_threshold"
    assert any(
        3.8 <= p["start_seconds"] <= 4.3 and p["duration_seconds"] >= 1.8
        for p in pauses["long_pauses"]
    )


def test_multitrack_mkv_and_audio_only_formats(tmp_path: Path) -> None:
    _, layout, qa = _make_qa(tmp_path)

    # Multi-track MKV: track 0 = clean -23 LUFS sine, track 1 = phase-inverted stereo.
    mkv = tmp_path / "multitrack.mkv"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:d=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.07079458*sin(2*PI*1000*t)|0.07079458*sin(2*PI*1000*t):s=48000:d=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.2*sin(2*PI*440*t)|-0.2*sin(2*PI*440*t):s=48000:d=2",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(mkv),
        ]
    )
    r0 = qa.analyze(mkv, audio_stream=0)
    r1 = qa.analyze(mkv, audio_stream=1)
    assert r0["stream_info"]["total_audio_streams"] == 2
    assert not any(d["code"] == "phase_inversion" for d in r0["defects"])
    assert any(d["code"] == "phase_inversion" for d in r1["defects"])
    _, entry = layout.for_source(mkv)
    assert audio_qa_cache_path(entry, 0).is_file()
    assert audio_qa_cache_path(entry, 1).is_file()

    # Audio-only formats: WAV, MP3, FLAC, M4A.
    src_wav = _gen_audio(tmp_path / "fmt.wav", "aevalsrc=0.15*sin(2*PI*440*t):s=48000:d=2")
    src_mp3 = tmp_path / "fmt.mp3"
    src_flac = tmp_path / "fmt.flac"
    src_m4a = tmp_path / "fmt.m4a"
    _ffmpeg(["-i", str(src_wav), "-c:a", "libmp3lame", "-b:a", "128k", str(src_mp3)])
    _ffmpeg(["-i", str(src_wav), "-c:a", "flac", str(src_flac)])
    _ffmpeg(["-i", str(src_wav), "-c:a", "aac", "-b:a", "128k", str(src_m4a)])
    for audio_file in (src_wav, src_mp3, src_flac, src_m4a):
        res = qa.analyze(audio_file)
        assert res["status"] == "complete", f"Failed for {audio_file.suffix}"
        assert res["metrics"]["integrated_lufs"] is not None


def test_pure_silence_no_audio_and_corrupted_file(tmp_path: Path) -> None:
    _, _, qa = _make_qa(tmp_path)

    # 1. Pure silence
    sil = _gen_audio(tmp_path / "silence.wav", "anullsrc=r=48000:cl=stereo:d=2")
    r_sil = qa.analyze(sil)
    assert r_sil["status"] == "complete"
    assert r_sil["metrics"]["integrated_lufs"] is None
    assert r_sil["metrics"]["true_peak_dbtp"] is None
    assert any(w["code"] == "silence_only" for w in r_sil["warnings"])
    # Must be strictly valid JSON (no NaN/Infinity literals).
    json.dumps(r_sil, allow_nan=False)

    # 2. Video without audio stream
    no_audio = tmp_path / "no_audio.mp4"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:d=1",
            "-an",
            "-c:v",
            "libx264",
            str(no_audio),
        ]
    )
    r_no_audio = qa.analyze(no_audio)
    assert r_no_audio["status"] == "no_audio"
    assert r_no_audio["has_audio"] is False

    # 3. Corrupted audio file
    bad = tmp_path / "corrupted.wav"
    bad.write_bytes(b"NOT_A_VALID_RIFF_WAV_FILE" * 32)
    with pytest.raises(AudioQAError):
        qa.analyze(bad)

    # 4. Cooperative cancellation
    with pytest.raises(AudioQACancelledError):
        qa.analyze(sil, force=True, cancel_requested=lambda: True)


def test_mcp_tools_lifecycle_allowed_roots_compare_and_quality_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed_dir = tmp_path / "allowed"
    forbidden_dir = tmp_path / "forbidden"
    allowed_dir.mkdir()
    forbidden_dir.mkdir()

    # Clean quieter take (-24 LUFS) vs louder clipped take (-10 LUFS clipped)
    clean_take = _gen_audio(
        allowed_dir / "take_clean.wav",
        "aevalsrc=0.06*sin(2*PI*440*t)|0.06*sin(2*PI*440*t):s=48000:d=3",
    )
    clipped_take = _gen_audio(
        allowed_dir / "take_clipped.wav",
        "aevalsrc=2.5*sin(2*PI*440*t)|2.5*sin(2*PI*440*t):s=48000:d=3",
    )
    outside_take = _gen_audio(
        forbidden_dir / "outside.wav",
        "aevalsrc=0.1*sin(2*PI*440*t):s=48000:d=2",
    )

    monkeypatch.setenv("VIDEO_MCP_ALLOWED_ROOTS", str(allowed_dir))
    monkeypatch.setenv("VIDEO_MCP_REQUIRE_ALLOWED_ROOTS", "1")
    app.shutdown_runtime()
    runtime = app.Runtime(project_root=tmp_path)
    monkeypatch.setattr(app, "_runtime", runtime)
    try:
        # 1. Allowed roots enforced on all 4 new MCP tools.
        assert "error" in app.start_audio_qa(str(outside_take))
        assert "error" in app.get_audio_qa(str(outside_take))
        assert "error" in app.compare_voice_takes([str(clean_take), str(outside_take)])
        assert "error" in app.get_video_quality_report(str(outside_take))

        # 2. get_audio_qa before running reports not_ready cleanly.
        before = app.get_audio_qa(str(clean_take))
        assert before["ready"] is False
        assert before["status"] == "not_ready"

        # 3. Background start_audio_qa -> worker completes -> get_audio_qa reads cache.
        started = app.start_audio_qa(str(clean_take), target_profile="voiceover")
        assert started["status"] in {"queued", "running", "completed"}
        done = _wait_job_done(runtime.jobs, started["job_id"])
        assert done["status"] == "completed", done.get("error")

        # Second start_audio_qa hits cache immediately.
        second = app.start_audio_qa(str(clean_take), target_profile="voiceover")
        assert second.get("cache_hit") is True

        # get_audio_qa with pagination.
        fetched = app.get_audio_qa(str(clean_take), start_seconds=0.0, max_windows=2)
        assert fetched["ready"] is True
        assert len(fetched["windows"]) == 2
        assert fetched["truncated"] is True
        assert fetched["next_start_seconds"] is not None

        # 4. compare_voice_takes: clean quieter take MUST outrank louder clipped take!
        cmp_res = app.compare_voice_takes(
            [str(clipped_take), str(clean_take)],
            reference_text="hello world test",
            target_profile="voiceover",
        )
        assert cmp_res["best_take"] == str(clean_take.resolve())
        ranked = cmp_res["ranked_takes"]
        assert len(ranked) == 2
        assert ranked[0]["path"] == str(clean_take.resolve())
        assert ranked[0]["disqualified"] is False
        assert ranked[0]["speech_and_fluency"]["status"] == "not_evaluated"
        assert ranked[1]["path"] == str(clipped_take.resolve())
        assert ranked[1]["disqualified"] is True
        assert "digital_clipping" in ranked[1]["disqualifiers"]

        # Seed a cached transcript for clean_take and verify speech_and_fluency becomes evaluated.
        fp, entry = runtime.layout.for_source(clean_take)
        atomic_write_json(
            entry.transcript_manifest_path,
            {
                "fingerprint": fp.cache_key,
                "source": str(fp.path),
                "status": "completed",
                "backend": "openai-whisper",
                "model": "small",
                "language_detected": "en",
                "total_chunks": 1,
                "completed_chunks": 1,
                "processed_chunks": 1,
                "failed_chunks": 0,
                "chunks": [{"index": 0, "status": "completed"}],
                "segments": [
                    {"start_seconds": 0.0, "end_seconds": 2.5, "text": "hello world test", "avg_logprob": -0.15}
                ],
                "errors": [],
            },
        )
        cmp_with_tx = app.compare_voice_takes(
            [str(clean_take)],
            reference_text="hello world test",
        )
        sf = cmp_with_tx["ranked_takes"][0]["speech_and_fluency"]
        assert sf["status"] == "evaluated"
        assert sf["reference_similarity"] == pytest.approx(1.0, abs=0.01)

        # 5. get_video_quality_report explicitly lists missing/unverified components.
        qrep = app.get_video_quality_report(str(clean_take))
        assert qrep["complete"] is False
        assert "audio_qa_a0" in qrep["components_available"]
        assert "transcript" in qrep["components_available"]
        assert "metadata" in qrep["components_missing"]
        assert "scene_index" in qrep["components_missing"]
        assert "vfr_check" in qrep["unverified_checks"]
    finally:
        app.shutdown_runtime()

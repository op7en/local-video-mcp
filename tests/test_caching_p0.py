from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from video_mcp import app, worker
from video_mcp.cache import CacheLayout, SourceFingerprint
from video_mcp.config import Settings
from video_mcp.jobs import JobManager
from video_mcp.media import MediaAnalyzer
from video_mcp.store import JobStore
from video_mcp.subprocesses import CommandResult, SubprocessRunner
import video_mcp.transcription as tr
from video_mcp.transcription import transcribe_chunks


class _StubRunner:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, argv: Any, **kwargs: Any) -> CommandResult:
        del kwargs
        cmd = [str(x) for x in argv]
        self.calls += 1
        if "-show_entries" in cmd:
            return CommandResult(tuple(cmd), 0, '{"format":{"duration":"10.0"}}', "", 0.01, None)
        out = Path(cmd[-1])
        import wave

        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x01\x00" * 1600)
        return CommandResult(tuple(cmd), 0, "", "", 0.01, None)


class _StubBackend:
    name = "fake-whisper"
    model_name = "base"

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio_path: Path, language: str = "auto") -> dict[str, Any]:
        del audio_path, language
        self.calls += 1
        return {
            "detected_language": "en",
            "segments": [{"start_seconds": 0.5, "end_seconds": 1.5, "text": f"run {self.calls}"}],
        }


def test_transcribe_chunks_force_true_recomputes_cached_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        transcription_chunk_seconds=10.0,
        transcription_overlap_seconds=1.0,
    )
    layout = CacheLayout.from_settings(settings)
    runner = _StubRunner()
    backend = _StubBackend()
    monkeypatch.setattr(tr, "create_backend", lambda s, d: backend)

    first = transcribe_chunks(source, layout, settings, runner, end_seconds=10.0)
    assert backend.calls == 1
    assert first["segments"][0]["text"] == "run 1"

    # Without force, cached chunk is reused.
    second = transcribe_chunks(source, layout, settings, runner, end_seconds=10.0, force=False)
    assert backend.calls == 1
    assert second["segments"][0]["text"] == "run 1"

    # With force=True, chunk MUST be re-transcribed!
    third = transcribe_chunks(source, layout, settings, runner, end_seconds=10.0, force=True)
    assert backend.calls == 2
    assert third["segments"][0]["text"] == "run 2"


def test_partial_scene_and_audio_cache_recover_on_retry_without_force(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    import os

    project = (tmp_path / "project").resolve()
    project.mkdir()
    ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        scene_sample_count=4,
        thumbnail_width=160,
    )
    layout = CacheLayout.from_settings(settings)

    class _FailOnceRunner:
        def __init__(self) -> None:
            self.delegate = SubprocessRunner(poll_interval_seconds=0.02)
            self.failed_frame = False
            self.failed_astats = False

        def run(self, argv: Any, **kwargs: Any) -> CommandResult:
            cmd = tuple(os.fspath(x) for x in argv)
            if "-frames:v" in cmd and not self.failed_frame:
                self.failed_frame = True
                return CommandResult(cmd, 1, "", "transient frame failure", 0.001, 0)
            if any("astats" in part for part in cmd) and not self.failed_astats:
                self.failed_astats = True
                return CommandResult(cmd, 1, "", "transient astats failure", 0.001, 0)
            return self.delegate.run(argv, **kwargs)

    analyzer = MediaAnalyzer(settings, layout, _FailOnceRunner())

    # First calls produce partial/errored cache artifacts.
    first_scene = analyzer.build_scene_index(synthetic_video, force=False)
    assert first_scene["errors"]
    first_audio = analyzer.analyze_audio(synthetic_video, force=False)
    assert first_audio["status"] == "partial" and first_audio["errors"]

    # Retry with force=False MUST NOT serve poisoned partial cache!
    retry_scene = analyzer.build_scene_index(synthetic_video, force=False)
    assert retry_scene["cache_hit"] is False
    assert retry_scene["errors"] == []

    retry_audio = analyzer.analyze_audio(synthetic_video, force=False)
    assert retry_audio["cache_hit"] is False
    assert retry_audio["status"] == "complete"
    assert retry_audio["errors"] == []


def test_get_video_info_rejects_corrupt_or_mismatched_cached_metadata(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    import os

    project = (tmp_path / "project").resolve()
    project.mkdir()
    ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    layout = CacheLayout.from_settings(settings)
    _, entry = layout.for_source(synthetic_video)
    layout.write_json(entry.metadata_path, {"fingerprint": "0" * 64, "duration_seconds": -5})

    analyzer = MediaAnalyzer(settings, layout)
    refreshed = analyzer.get_video_info(synthetic_video, force=False)
    assert refreshed["cache_hit"] is False
    assert refreshed["duration_seconds"] > 0


def test_config_audio_window_and_scene_bounds_match_media_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="AUDIO_ACTIVITY_WINDOW_SECONDS"):
        Settings.from_env(tmp_path, {"AUDIO_ACTIVITY_WINDOW_SECONDS": "0.1"})
    with pytest.raises(ValueError, match="SCENE_SAMPLE_COUNT"):
        Settings.from_env(tmp_path, {"SCENE_SAMPLE_COUNT": "500"})
    with pytest.raises(ValueError, match="AUDIO_SILENCE_THRESHOLD_DB"):
        Settings.from_env(tmp_path, {"AUDIO_SILENCE_THRESHOLD_DB": "0.0"})


def test_whisper_backend_auto_resolves_canonical_model_dir(tmp_path: Path) -> None:
    settings = Settings.from_env(tmp_path, {"WHISPER_BACKEND": "auto"})
    expected_name = (
        "faster-whisper"
        if importlib.util.find_spec("faster_whisper") is not None
        else "openai-whisper"
    )
    assert settings.whisper_model_dir.name == expected_name
    assert settings.whisper_model_dir.name != "auto"


def test_get_transcript_does_not_mix_different_models_or_mismatched_range_fingerprints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        whisper_backend="openai-whisper",
        whisper_model="small",
    )
    layout = CacheLayout.from_settings(settings)
    fingerprint, entry = layout.for_source(source)

    # Full manifest produced by model="small", language="ru"
    layout.write_json(
        entry.transcript_manifest_path,
        {
            "fingerprint": fingerprint.cache_key,
            "created_at": "2026-08-24T10:00:00+00:00",
            "status": "completed",
            "backend": "openai-whisper",
            "model": "small",
            "language_requested": "ru",
            "failed_chunks": 0,
            "segments": [
                {"start_seconds": 1.0, "end_seconds": 4.0, "text": "точная русская фраза"},
            ],
        },
    )
    # Newer range manifest from a DIFFERENT model/language ("tiny", "en")
    layout.write_json(
        entry.transcript_dir / "ranges" / "tiny-en" / "manifest.json",
        {
            "fingerprint": fingerprint.cache_key,
            "created_at": "2026-08-24T12:00:00+00:00",
            "status": "completed",
            "backend": "openai-whisper",
            "model": "tiny",
            "language_requested": "en",
            "failed_chunks": 2,
            "segments": [
                {"start_seconds": 1.0, "end_seconds": 4.0, "text": "wrong english hallucination"},
            ],
        },
    )
    # Range manifest with a MISMATCHED fingerprint
    layout.write_json(
        entry.transcript_dir / "ranges" / "wrong-fp" / "manifest.json",
        {
            "fingerprint": "0" * 64,
            "created_at": "2026-08-24T13:00:00+00:00",
            "status": "completed",
            "backend": "openai-whisper",
            "model": "small",
            "language_requested": "ru",
            "failed_chunks": 1,
            "segments": [
                {"start_seconds": 5.0, "end_seconds": 8.0, "text": "foreign file segment"},
            ],
        },
    )

    class _RuntimeStub:
        def __init__(self) -> None:
            self.settings = settings
            self.layout = layout

    monkeypatch.setattr(app, "_runtime", _RuntimeStub())

    result = app.get_transcript(str(source), 0, 30)
    assert [seg["text"] for seg in result["segments"]] == ["точная русская фраза"]
    assert result["failed_chunks"] == 0

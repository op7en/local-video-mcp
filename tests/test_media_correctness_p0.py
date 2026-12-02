from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any
import wave

import pytest

from video_mcp import app
from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
from video_mcp.media import MediaAnalyzer
from video_mcp.subprocesses import CommandResult, SubprocessRunner
import video_mcp.transcription as tr
from video_mcp.transcription import transcribe_chunks


def _ffprobe_for(ffmpeg_bin: str) -> str:
    return str(Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))


def test_empty_78_byte_ffmpeg_wav_is_detected_and_skips_whisper(
    tmp_path: Path,
    ffmpeg_bin: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    # 2s video with only 1s audio -> extracting audio chunk at [1.5, 2.0] yields 0-sample 78-byte WAV.
    source = project / "short_audio_tail.mp4"
    gen = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=12:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=_ffprobe_for(ffmpeg_bin),
        transcription_chunk_seconds=1.0,
        transcription_overlap_seconds=0.0,
    )
    layout = CacheLayout.from_settings(settings)

    class _CountingBackend:
        name = "fake-whisper"
        model_name = "base"

        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, audio_path: Path, language: str = "auto") -> dict[str, Any]:
            del language
            self.calls += 1
            with wave.open(str(audio_path), "rb") as wf:
                assert wf.getnframes() > 0, "Empty WAV chunk must never reach Whisper backend"
            return {"detected_language": "en", "segments": [{"start_seconds": 0.1, "end_seconds": 0.5, "text": "ok"}]}

    backend = _CountingBackend()
    monkeypatch.setattr(tr, "create_backend", lambda s, d: backend)

    manifest = transcribe_chunks(
        source,
        layout,
        settings,
        SubprocessRunner(poll_interval_seconds=0.02),
        start_seconds=1.5,
        end_seconds=2.0,
    )
    assert manifest["status"] == "completed"
    assert manifest["failed_chunks"] == 0
    assert manifest["segments"] == []
    assert backend.calls == 0


def test_contact_sheet_and_scene_index_succeed_when_audio_is_longer_than_video(
    tmp_path: Path,
    ffmpeg_bin: str,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "audio_longer_than_video.mp4"
    # 3s video + 6s audio (NO -shortest): format.duration ~6.0s, video.duration ~3.0s!
    gen = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=12:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=6",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=_ffprobe_for(ffmpeg_bin),
        scene_sample_count=6,
        thumbnail_width=160,
    )
    layout = CacheLayout.from_settings(settings)
    analyzer = MediaAnalyzer(settings, layout)

    info = analyzer.get_video_info(source, force=True)
    assert info["video_duration_seconds"] == pytest.approx(3.0, abs=0.25)
    assert info["audio_duration_seconds"] == pytest.approx(6.0, abs=0.25)

    sheet = analyzer.contact_sheet(source, frame_count=6, columns=3, force=True)
    _, entry = layout.for_source(source)
    assert sheet.parent == entry.contact_sheets_dir

    scene = analyzer.build_scene_index(source, force=True)
    assert scene["errors"] == []
    assert scene["sample_count_succeeded"] == 6


def test_multitrack_metadata_and_explicit_audio_stream_mapping(
    tmp_path: Path,
    ffmpeg_bin: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "multitrack.mkv"
    # Track 0: mono 440Hz; Track 1: stereo 880Hz
    gen = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=12:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=2",
            "-filter_complex",
            "[2:a]aformat=channel_layouts=stereo[a2]",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "[a2]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=_ffprobe_for(ffmpeg_bin),
    )
    layout = CacheLayout.from_settings(settings)
    commands: list[list[str]] = []

    class _RecRunner:
        def __init__(self) -> None:
            self.delegate = SubprocessRunner(poll_interval_seconds=0.02)

        def run(self, argv: Any, **kwargs: Any) -> CommandResult:
            cmd = [os.fspath(x) for x in argv]
            commands.append(cmd)
            return self.delegate.run(argv, **kwargs)

    runner = _RecRunner()
    analyzer = MediaAnalyzer(settings, layout, runner)
    info = analyzer.get_video_info(source, force=True)
    assert len(info["audio_streams"]) == 2
    assert info["audio_streams"][0]["channels"] == 1
    assert info["audio_streams"][1]["channels"] == 2

    class _StubBackend:
        name = "fake-whisper"
        model_name = "base"

        def transcribe(self, audio_path: Path, language: str = "auto") -> dict[str, Any]:
            del audio_path, language
            return {"detected_language": "en", "segments": []}

    monkeypatch.setattr(tr, "create_backend", lambda s, d: _StubBackend())
    transcribe_chunks(source, layout, settings, runner, end_seconds=1.0, audio_stream=1)
    ffmpeg_tr = [c for c in commands if "pcm_s16le" in c]
    assert ffmpeg_tr and "-map" in ffmpeg_tr[0]
    assert ffmpeg_tr[0][ffmpeg_tr[0].index("-map") + 1] == "0:a:1"


def test_list_videos_single_file_includes_mtime_ns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIDEO_MCP_ALLOWED_ROOTS", str(tmp_path))
    video = tmp_path / "single.mp4"
    video.write_bytes(b"1234")
    items = app.list_videos(str(video))
    assert len(items) == 1
    assert "mtime_ns" in items[0]
    assert items[0]["size_bytes"] == 4


def test_main_initializes_runtime_before_running_stdio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(app, "_configure_logging", lambda: order.append("log"))
    monkeypatch.setattr(app, "get_runtime", lambda: order.append("runtime"))
    monkeypatch.setattr(app.mcp, "run", lambda transport: order.append(f"run:{transport}"))
    monkeypatch.setattr(app, "shutdown_runtime", lambda: order.append("shutdown"))

    assert app.main() == 0
    assert order == ["log", "runtime", "run:stdio", "shutdown"]

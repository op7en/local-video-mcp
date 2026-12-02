from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from PIL import Image
import pytest

from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
from video_mcp.media import ContactSheetLimitError, MediaAnalyzer
from video_mcp.subprocesses import CommandResult, SubprocessRunner


class RecordingRunner:
    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.delegate = SubprocessRunner(poll_interval_seconds=0.02)

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        **kwargs: Any,
    ) -> CommandResult:
        self.commands.append(tuple(os.fspath(argument) for argument in argv))
        return self.delegate.run(argv, **kwargs)


class FailNthFrameRunner(RecordingRunner):
    def __init__(self, failed_frame_number: int) -> None:
        super().__init__()
        self.failed_frame_number = failed_frame_number
        self.frame_calls = 0

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        **kwargs: Any,
    ) -> CommandResult:
        command = tuple(os.fspath(argument) for argument in argv)
        self.commands.append(command)
        if "-frames:v" in command:
            self.frame_calls += 1
            if self.frame_calls == self.failed_frame_number:
                return CommandResult(
                    argv=command,
                    returncode=1,
                    stdout="",
                    stderr="intentional per-sample FFmpeg failure",
                    duration_seconds=0.001,
                    peak_rss_bytes=0,
                )
        return self.delegate.run(argv, **kwargs)


def _ffprobe_bin(ffmpeg_bin: str) -> str:
    discovered = shutil.which("ffprobe")
    if discovered is not None:
        return discovered
    candidate = Path(ffmpeg_bin)
    replacement = "ffprobe.exe" if candidate.suffix.casefold() == ".exe" else "ffprobe"
    sibling = candidate.with_name(replacement)
    if sibling.is_file():
        return str(sibling)
    pytest.skip("ffprobe is not available")


def _settings(tmp_path: Path, ffmpeg_bin: str, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "project_root": tmp_path.resolve(),
        "cache_dir": (tmp_path / ".analysis-cache").resolve(),
        "ffmpeg_bin": ffmpeg_bin,
        "ffprobe_bin": _ffprobe_bin(ffmpeg_bin),
        "ffprobe_timeout_seconds": 15.0,
        "ffmpeg_timeout_seconds": 60.0,
        "frame_timeout_seconds": 30.0,
        "scene_sample_count": 6,
        "scene_threshold": 0.05,
        "audio_silence_threshold_db": -35.0,
        "audio_silence_min_seconds": 0.4,
        "audio_activity_window_seconds": 1.0,
        "thumbnail_width": 160,
    }
    values.update(overrides)
    return Settings(**values)


def _analyzer(
    tmp_path: Path,
    ffmpeg_bin: str,
    runner: RecordingRunner | None = None,
    **settings_overrides: Any,
) -> tuple[MediaAnalyzer, CacheLayout]:
    settings = _settings(tmp_path, ffmpeg_bin, **settings_overrides)
    layout = CacheLayout.from_settings(settings)
    return MediaAnalyzer(settings, layout, runner), layout


def _frame_commands(commands: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return [command for command in commands if "-frames:v" in command]


def _argument_after(command: tuple[str, ...], option: str) -> str:
    return command[command.index(option) + 1]


def _assert_interval(
    interval: dict[str, float], start: float, end: float, tolerance: float = 0.15
) -> None:
    assert interval["start_seconds"] == pytest.approx(start, abs=tolerance)
    assert interval["end_seconds"] == pytest.approx(end, abs=tolerance)


def test_metadata_is_cached_and_preserves_unicode_source(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = RecordingRunner()
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin, runner)
    before = synthetic_video.stat()

    first = analyzer.get_video_info(synthetic_video)
    commands_after_first = len(runner.commands)
    second = analyzer.get_video_info(synthetic_video)

    assert first["name"] == "синтетическое видео.mp4"
    assert first["path"] == str(synthetic_video.resolve())
    assert first["duration_seconds"] == pytest.approx(8.0, abs=0.05)
    assert first["width"] == 640
    assert first["height"] == 360
    assert first["fps"] == pytest.approx(24.0, abs=0.05)
    assert first["video_codec"] == "h264"
    assert first["audio_codec"] == "aac"
    assert first["has_audio"] is True
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert len(runner.commands) == commands_after_first == 1

    fingerprint, entry = layout.for_source(synthetic_video)
    assert first["fingerprint"] == fingerprint.cache_key
    assert entry.metadata_path.is_file()
    after = synthetic_video.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_frame_far_seek_is_deterministic_and_places_ss_before_input(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = RecordingRunner()
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin, runner)
    before = synthetic_video.stat()

    frame = analyzer.extract_frame(synthetic_video, 6.5)
    first_command_count = len(runner.commands)
    cached = analyzer.extract_frame(synthetic_video, 6.5)

    assert frame == cached
    assert frame.is_relative_to(layout.root)
    assert frame.is_file() and frame.stat().st_size > 0
    assert len(runner.commands) == first_command_count == 1
    command = _frame_commands(runner.commands)[0]
    assert "-nostdin" in command
    assert command.index("-ss") < command.index("-i")
    assert float(_argument_after(command, "-ss")) == pytest.approx(6.5)
    assert _argument_after(command, "-i") == str(synthetic_video.resolve())
    assert _argument_after(command, "-frames:v") == "1"
    assert Path(command[-1]).name.startswith("fr-")
    assert len(Path(command[-1]).name) <= 20
    with Image.open(frame) as image:
        assert image.width == 160
        assert image.height > 0

    after = synthetic_video.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_contact_sheet_uses_independent_fast_seeks_in_requested_range(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = RecordingRunner()
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin, runner)

    sheet = analyzer.contact_sheet(
        synthetic_video,
        start_seconds=1.0,
        end_seconds=7.0,
        frame_count=12,
        columns=4,
    )
    command_count = len(runner.commands)
    cached = analyzer.contact_sheet(
        synthetic_video,
        start_seconds=1.0,
        end_seconds=7.0,
        frame_count=12,
        columns=4,
    )

    frames = _frame_commands(runner.commands)
    assert len(frames) == 12
    assert all(command.index("-ss") < command.index("-i") for command in frames)
    assert [float(_argument_after(command, "-ss")) for command in frames] == pytest.approx(
        [1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25, 5.75, 6.25, 6.75]
    )
    assert all(_argument_after(command, "-i") == str(synthetic_video.resolve()) for command in frames)
    assert not any("tile=" in argument or argument.startswith("fps=") for command in frames for argument in command)
    assert sheet == cached
    assert sheet.is_relative_to(layout.root)
    assert len(runner.commands) == command_count
    with Image.open(sheet) as image:
        assert image.width > 4 * 160
        assert image.height > 0


def test_partial_contact_sheet_is_not_reused_and_failed_seek_is_retried(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = FailNthFrameRunner(failed_frame_number=3)
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin, runner)
    request = {
        "start_seconds": 1.0,
        "end_seconds": 7.0,
        "frame_count": 4,
        "columns": 2,
    }

    partial = analyzer.contact_sheet(synthetic_video, **request)
    _, entry = layout.for_source(synthetic_video)
    first_commands = _frame_commands(runner.commands)

    assert len(first_commands) == 4
    assert partial.is_file()
    assert partial.parent == entry.temp_dir
    assert partial.name.startswith("partial-")
    assert not list(entry.contact_sheets_dir.glob("contact_sheet_*.jpg"))
    with Image.open(partial) as image:
        assert image.width > 0
        assert image.height > 0

    completed = analyzer.contact_sheet(synthetic_video, **request)
    retried_commands = _frame_commands(runner.commands)

    assert len(retried_commands) == 5
    assert float(_argument_after(retried_commands[-1], "-ss")) == pytest.approx(4.75)
    assert completed.is_file()
    assert completed.parent == entry.contact_sheets_dir
    assert completed != partial

    command_count = len(runner.commands)
    cached = analyzer.contact_sheet(synthetic_video, **request)

    assert cached == completed
    assert len(runner.commands) == command_count


def test_contact_sheet_rejects_oversized_request_before_frame_extraction(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = RecordingRunner()
    analyzer, layout = _analyzer(
        tmp_path,
        ffmpeg_bin,
        runner,
        thumbnail_width=3840,
    )
    before = synthetic_video.stat()

    with pytest.raises(ContactSheetLimitError) as caught:
        analyzer.contact_sheet(
            synthetic_video,
            frame_count=48,
            columns=4,
            force=True,
        )

    details = caught.value.details
    assert details["code"] == "contact_sheet_too_large"
    assert details["frame_count"] == 48
    assert details["columns"] == 4
    assert details["tile_width"] == 3840
    assert details["sheet_pixels"] > details["max_sheet_pixels"]
    assert "sheet_pixels" in details["violations"]
    assert _frame_commands(runner.commands) == []
    assert len(runner.commands) == 1  # Metadata probe only; no frame was decoded.
    assert not list(layout.root.rglob("contact_sheet_*.jpg"))
    after = synthetic_video.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_nonexistent_media_is_rejected_before_child_process(
    tmp_path: Path,
    ffmpeg_bin: str,
) -> None:
    runner = RecordingRunner()
    analyzer, _ = _analyzer(tmp_path, ffmpeg_bin, runner)
    missing = tmp_path / "нет такого видео.mp4"

    with pytest.raises(FileNotFoundError):
        analyzer.get_video_info(missing)
    with pytest.raises(FileNotFoundError):
        analyzer.extract_frame(missing, 1.0)
    with pytest.raises(FileNotFoundError):
        analyzer.contact_sheet(missing)
    assert runner.commands == []


def test_scene_index_reports_every_sample_and_survives_one_failed_frame(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    runner = FailNthFrameRunner(failed_frame_number=3)
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin, runner)
    progress: list[tuple[int, int]] = []

    result = analyzer.build_scene_index(
        synthetic_video,
        force=True,
        progress=lambda completed, total: progress.append((completed, total)),
    )

    assert progress == [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]
    assert result["sample_count_requested"] == 6
    assert result["sample_count_succeeded"] == 5
    assert len(result["errors"]) == 1
    assert result["errors"][0]["error"].endswith("intentional per-sample FFmpeg failure")
    assert result["representative_timestamps"]
    assert len(_frame_commands(runner.commands)) == 6
    assert all(
        Path(sample["thumbnail_path"]).is_relative_to(layout.root)
        for sample in result["samples"]
        if "thumbnail_path" in sample
    )


def test_scene_cache_is_invalidated_by_semantic_configuration(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    first_analyzer, _ = _analyzer(tmp_path, ffmpeg_bin)
    first = first_analyzer.build_scene_index(synthetic_video)
    same = first_analyzer.build_scene_index(synthetic_video)

    changed_analyzer, _ = _analyzer(
        tmp_path,
        ffmpeg_bin,
        scene_threshold=0.2,
    )
    changed = changed_analyzer.build_scene_index(synthetic_video)

    assert first["cache_hit"] is False
    assert same["cache_hit"] is True
    assert changed["cache_hit"] is False
    assert changed["scene_threshold"] == pytest.approx(0.2)
    assert changed["thumbnail_width"] == 160


def test_audio_analysis_finds_silence_speech_loudness_and_activity(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    analyzer, layout = _analyzer(tmp_path, ffmpeg_bin)
    before = synthetic_video.stat()

    result = analyzer.analyze_audio(synthetic_video, force=True)

    assert result["status"] == "complete"
    assert result["has_audio"] is True
    assert result["errors"] == []
    assert len(result["silence_intervals"]) == 2
    _assert_interval(result["silence_intervals"][0], 2.0, 4.0)
    _assert_interval(result["silence_intervals"][1], 6.0, 8.0)
    assert len(result["speech_intervals"]) == 2
    _assert_interval(result["speech_intervals"][0], 0.0, 2.0)
    _assert_interval(result["speech_intervals"][1], 4.0, 6.0)
    assert result["summary"]["silence_seconds"] == pytest.approx(4.0, abs=0.25)
    assert result["summary"]["speech_seconds"] == pytest.approx(4.0, abs=0.25)
    assert result["summary"]["silence_ratio"] == pytest.approx(0.5, abs=0.04)
    assert result["loudness"]["mean_volume_db"] is not None
    assert result["loudness"]["max_volume_db"] is not None
    assert len(result["activity_windows"]) >= 7
    assert any(window["is_active"] for window in result["activity_windows"])
    assert any(not window["is_active"] for window in result["activity_windows"])
    assert Path(layout.for_source(synthetic_video)[1].audio_activity_path).is_file()

    after = synthetic_video.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_audio_cache_is_invalidated_by_semantic_configuration(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
    first_analyzer, _ = _analyzer(tmp_path, ffmpeg_bin)
    first = first_analyzer.analyze_audio(synthetic_video)
    same = first_analyzer.analyze_audio(synthetic_video)

    changed_analyzer, _ = _analyzer(
        tmp_path,
        ffmpeg_bin,
        audio_activity_window_seconds=2.0,
    )
    changed = changed_analyzer.analyze_audio(synthetic_video)

    assert first["cache_hit"] is False
    assert same["cache_hit"] is True
    assert changed["cache_hit"] is False
    assert changed["activity_window_seconds"] == pytest.approx(2.0)


def test_audio_analysis_handles_video_without_audio(
    tmp_path: Path,
    ffmpeg_bin: str,
) -> None:
    source = tmp_path / "Юникод без аудио" / "немое видео.mp4"
    source.parent.mkdir(parents=True)
    completed = subprocess.run(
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
            "testsrc2=size=320x180:rate=12:duration=2",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            str(source),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
        shell=False,
    )
    assert completed.returncode == 0, completed.stderr
    analyzer, _ = _analyzer(tmp_path, ffmpeg_bin)

    result = analyzer.analyze_audio(source, force=True)

    assert result["status"] == "no_audio"
    assert result["has_audio"] is False
    assert result["silence_intervals"] == []
    assert result["speech_intervals"] == []
    assert result["activity_windows"] == []
    assert result["loudness"] == {"mean_volume_db": None, "max_volume_db": None}
    assert result["summary"]["silence_ratio"] is None
    assert result["errors"] == []

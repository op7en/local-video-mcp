from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
import video_mcp.transcription as transcription
from video_mcp.transcription import (
    FasterWhisperBackend,
    OpenAIWhisperBackend,
    TranscriptionCancelled,
    build_chunks,
    create_backend,
    merge_chunk_segments,
    transcribe_chunks,
)


@dataclass(slots=True)
class FakeCommandResult:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.01
    peak_rss_bytes: int | None = 4096
    timed_out: bool = False
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.cancelled


class FakeRunner:
    def __init__(
        self,
        *,
        duration_seconds: float = 25.0,
        failed_chunks: set[int] | None = None,
    ) -> None:
        self.duration_seconds = duration_seconds
        self.failed_chunks = failed_chunks or set()
        self.commands: list[list[str]] = []

    def run(
        self,
        argv: list[str],
        *,
        timeout_seconds: float | None = None,
        cancel_requested: Any = None,
        cwd: Path | None = None,
        env: Any = None,
    ) -> FakeCommandResult:
        del timeout_seconds, cwd, env
        command = [str(value) for value in argv]
        self.commands.append(command)
        if cancel_requested is not None and cancel_requested():
            return FakeCommandResult(returncode=-1, cancelled=True)

        if "-show_entries" in command:
            return FakeCommandResult(
                stdout=json.dumps({"format": {"duration": self.duration_seconds}})
            )

        output = Path(command[-1])
        chunk_index = int("".join(character for character in output.stem if character.isdigit()))
        if chunk_index in self.failed_chunks:
            return FakeCommandResult(returncode=1, stderr="synthetic ffmpeg failure")
        output.write_bytes(b"RIFF" + b"0" * 100)
        return FakeCommandResult()

    @property
    def ffmpeg_commands(self) -> list[list[str]]:
        return [command for command in self.commands if "-show_entries" not in command]


class FakeBackend:
    name = "fake-whisper"
    model_name = "base"

    def __init__(self, *, failed_calls: set[int] | None = None) -> None:
        self.failed_calls = failed_calls or set()
        self.calls = 0

    def transcribe(self, audio_path: Path, language: str = "auto") -> dict[str, Any]:
        del audio_path, language
        call = self.calls
        self.calls += 1
        if call in self.failed_calls:
            raise RuntimeError("synthetic backend failure")
        return {
            "detected_language": "ru",
            "segments": [
                {
                    "start_seconds": 1.0,
                    "end_seconds": 2.0,
                    "text": f"chunk {call}",
                }
            ],
        }


def _project_settings(
    project: Path,
    *,
    chunk_seconds: float = 10.0,
    overlap_seconds: float = 2.0,
) -> Settings:
    return Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        ffmpeg_bin="ffmpeg-test",
        ffprobe_bin="ffprobe-test",
        transcription_chunk_seconds=chunk_seconds,
        transcription_overlap_seconds=overlap_seconds,
        transcription_chunk_timeout_seconds=30.0,
    )


def _source(project: Path) -> Path:
    folder = project / "Юникод путь с пробелами"
    folder.mkdir(parents=True)
    source = folder / "исходник №1.mp4"
    source.write_bytes(b"synthetic-video")
    return source


def _install_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend: FakeBackend,
) -> None:
    monkeypatch.setattr(
        transcription,
        "create_backend",
        lambda settings, model_dir: backend,
    )


def test_build_chunks_uses_overlap_midpoints_for_non_overlapping_cores() -> None:
    chunks = build_chunks(0, 400, chunk_seconds=180, overlap_seconds=5)

    assert [
        (
            chunk.index,
            chunk.start_seconds,
            chunk.end_seconds,
            chunk.core_start_seconds,
            chunk.core_end_seconds,
        )
        for chunk in chunks
    ] == [
        (0, 0.0, 180.0, 0.0, 177.5),
        (1, 175.0, 355.0, 177.5, 352.5),
        (2, 350.0, 400.0, 352.5, 400.0),
    ]
    assert all(
        left.core_end_seconds == right.core_start_seconds
        for left, right in zip(chunks, chunks[1:])
    )


def test_build_chunks_handles_single_exact_and_empty_ranges() -> None:
    assert build_chunks(15, 15) == []

    single = build_chunks(15, 195, chunk_seconds=180, overlap_seconds=5)
    assert len(single) == 1
    assert single[0].start_seconds == 15
    assert single[0].end_seconds == 195
    assert single[0].core_start_seconds == 15
    assert single[0].core_end_seconds == 195


@pytest.mark.parametrize(
    ("start", "end", "chunk_seconds", "overlap_seconds", "message"),
    [
        (-1, 10, 5, 1, "start_seconds"),
        (10, 9, 5, 1, "end_seconds"),
        (0, 10, 0, 0, "chunk_seconds"),
        (0, 10, 5, -1, "overlap_seconds"),
        (0, 10, 5, 5, "smaller than chunk_seconds"),
        (0, 10, float("nan"), 1, "finite"),
        (0, float("inf"), 5, 1, "finite"),
    ],
)
def test_build_chunks_rejects_invalid_parameters(
    start: float,
    end: float,
    chunk_seconds: float,
    overlap_seconds: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build_chunks(start, end, chunk_seconds, overlap_seconds)


def test_merge_chunk_segments_offsets_local_timestamps_and_deduplicates_overlap() -> None:
    chunks = build_chunks(0, 20, chunk_seconds=10, overlap_seconds=2)
    results = [
        {
            "status": "completed",
            "chunk": chunks[0].as_dict(),
            "timestamps_absolute": True,
            "segments": [
                {"start_seconds": 1, "end_seconds": 2, "text": " first  line "},
                {
                    "start_seconds": 8.5,
                    "end_seconds": 9.5,
                    "text": "boundary phrase",
                },
            ],
        },
        {
            "status": "completed",
            "chunk": chunks[1].as_dict(),
            "segments": [
                {"start": 0.5, "end": 1.5, "text": "boundary   phrase"},
                {"start": 2, "end": 3, "text": "second line"},
            ],
        },
        {
            "status": "completed",
            "chunk": chunks[2].as_dict(),
            "timestamps_absolute": True,
            "segments": [
                {"start": 17.5, "end": 18.5, "text": "last line"},
            ],
        },
    ]

    assert merge_chunk_segments(results) == [
        {"start_seconds": 1.0, "end_seconds": 2.0, "text": "first line"},
        {
            "start_seconds": 8.5,
            "end_seconds": 9.5,
            "text": "boundary phrase",
        },
        {"start_seconds": 10.0, "end_seconds": 11.0, "text": "second line"},
        {"start_seconds": 17.5, "end_seconds": 18.5, "text": "last line"},
    ]


def test_merge_keeps_overlap_fallback_when_owning_chunk_failed() -> None:
    chunks = build_chunks(0, 20, chunk_seconds=10, overlap_seconds=2)

    merged = merge_chunk_segments(
        [
            {
                "status": "completed",
                "chunk": chunks[0].as_dict(),
                "timestamps_absolute": True,
                "segments": [
                    {"start_seconds": 8.5, "end_seconds": 9.5, "text": "fallback"}
                ],
            },
            {
                "status": "error",
                "chunk": chunks[1].as_dict(),
                "timestamps_absolute": True,
                "segments": [],
            },
            {
                "status": "completed",
                "chunk": chunks[2].as_dict(),
                "timestamps_absolute": True,
                "segments": [],
            },
        ]
    )

    assert merged == [
        {"start_seconds": 8.5, "end_seconds": 9.5, "text": "fallback"}
    ]


def test_openai_backend_is_lazy_local_cpu_and_disables_fp16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls: list[tuple[str, dict[str, Any]]] = []
    transcribe_calls: list[tuple[str, dict[str, Any]]] = []

    class Model:
        def transcribe(self, audio: str, **kwargs: Any) -> dict[str, Any]:
            transcribe_calls.append((audio, kwargs))
            return {
                "language": "ru",
                "text": " тест ",
                "segments": [{"start": 0.2, "end": 0.8, "text": " тест "}],
            }

    fake_whisper = ModuleType("whisper")

    def load_model(name: str, **kwargs: Any) -> Model:
        load_calls.append((name, kwargs))
        return Model()

    fake_whisper.load_model = load_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    model_dir = tmp_path / "models" / "openai-whisper"
    backend = OpenAIWhisperBackend("base", model_dir)

    assert load_calls == []
    first = backend.transcribe(tmp_path / "аудио.wav", language="auto")
    backend.transcribe(tmp_path / "аудио.wav", language="ru")

    assert load_calls == [
        (
            "base",
            {"device": "cpu", "download_root": str(model_dir)},
        )
    ]
    assert transcribe_calls[0][1]["language"] is None
    assert transcribe_calls[0][1]["fp16"] is False
    assert transcribe_calls[0][1]["condition_on_previous_text"] is False
    assert first["segments"] == [
        {"start_seconds": 0.2, "end_seconds": 0.8, "text": "тест"}
    ]


def test_faster_backend_is_lazy_local_cpu_int8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_calls: list[tuple[str, dict[str, Any]]] = []
    transcribe_calls: list[tuple[str, dict[str, Any]]] = []

    class Segment:
        start = 0.3
        end = 0.9
        text = " речь "

    class Model:
        def transcribe(self, audio: str, **kwargs: Any) -> tuple[Any, Any]:
            transcribe_calls.append((audio, kwargs))
            return iter([Segment()]), SimpleNamespace(language="ru")

    fake_faster = ModuleType("faster_whisper")

    def whisper_model(name: str, **kwargs: Any) -> Model:
        constructor_calls.append((name, kwargs))
        return Model()

    fake_faster.WhisperModel = whisper_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster)
    model_dir = tmp_path / "models" / "faster-whisper"
    backend = FasterWhisperBackend("small", model_dir)

    assert constructor_calls == []
    result = backend.transcribe(tmp_path / "chunk.wav", language="ru")

    assert constructor_calls == [
        (
            "small",
            {
                    "device": "cpu",
                    "compute_type": "int8",
                    "download_root": str(model_dir),
                    "use_auth_token": False,
                },
        )
    ]
    assert transcribe_calls[0][1]["language"] == "ru"
    assert transcribe_calls[0][1]["beam_size"] == 1
    assert result["segments"] == [
        {"start_seconds": 0.3, "end_seconds": 0.9, "text": "речь"}
    ]


def test_create_backend_selects_aliases_and_rejects_unknown(tmp_path: Path) -> None:
    openai = create_backend(
        SimpleNamespace(whisper_backend="whisper", whisper_model="base"),
        tmp_path,
    )
    faster = create_backend(
        SimpleNamespace(whisper_backend="faster", whisper_model="small"),
        tmp_path,
    )

    assert isinstance(openai, OpenAIWhisperBackend)
    assert isinstance(faster, FasterWhisperBackend)
    with pytest.raises(ValueError, match="Unsupported whisper_backend"):
        create_backend(
            SimpleNamespace(whisper_backend="cloud", whisper_model="base"),
            tmp_path,
        )


def test_transcribe_chunks_accepts_short_model_directory_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner(duration_seconds=5.0)
    backend = FakeBackend()
    selected_model_dirs: list[Path] = []

    def select_backend(settings_arg: Any, model_dir: str | Path) -> FakeBackend:
        del settings_arg
        selected_model_dirs.append(Path(model_dir))
        return backend

    monkeypatch.setattr(transcription, "create_backend", select_backend)
    short_model_dir = tmp_path / "models" / "fw"

    manifest = transcribe_chunks(
        source,
        layout,
        settings,
        runner,
        end_seconds=5,
        model_dir_override=short_model_dir,
    )

    assert manifest["status"] == "completed"
    assert selected_model_dirs == [short_model_dir]


def test_backend_chunk_error_is_persisted_and_later_chunks_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner()
    backend = FakeBackend(failed_calls={1})
    _install_backend(monkeypatch, backend)
    progress_events: list[dict[str, Any]] = []

    manifest = transcribe_chunks(
        source,
        layout,
        settings,
        runner,
        end_seconds=25,
        progress=progress_events.append,
    )

    assert manifest["status"] == "partial"
    assert manifest["total_chunks"] == 3
    assert manifest["processed_chunks"] == 3
    assert manifest["completed_chunks"] == 2
    assert manifest["failed_chunks"] == 1
    assert backend.calls == 3
    assert len(runner.ffmpeg_commands) == 3
    assert progress_events[-1]["progress"] == 100.0
    assert progress_events[-1]["completed_chunks"] == 2
    assert progress_events[-1]["failed_chunks"] == 1

    _, entry = layout.for_source(source)
    persisted = layout.read_json(entry.transcript_manifest_path)
    assert persisted["status"] == "partial"
    chunk_payloads = [
        layout.read_json(path)
        for path in sorted(entry.transcript_chunks_dir.glob("*.json"))
    ]
    assert [payload["status"] for payload in chunk_payloads] == [
        "completed",
        "error",
        "completed",
    ]
    assert chunk_payloads[1]["error_type"] == "RuntimeError"


def test_failed_ffmpeg_chunk_does_not_abort_following_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner(failed_chunks={1})
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)

    manifest = transcribe_chunks(
        source,
        layout,
        settings,
        runner,
        end_seconds=25,
    )

    assert manifest["status"] == "partial"
    assert manifest["completed_chunks"] == 2
    assert manifest["failed_chunks"] == 1
    assert backend.calls == 2
    assert len(runner.ffmpeg_commands) == 3
    for command in runner.ffmpeg_commands:
        assert "-nostdin" in command
        assert command.index("-ss") < command.index("-i")


def test_successful_chunks_resume_from_cache_without_ffmpeg_or_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)

    first = transcribe_chunks(source, layout, settings, runner, end_seconds=25)
    first_runner_calls = len(runner.ffmpeg_commands)
    first_backend_calls = backend.calls
    progress_events: list[dict[str, Any]] = []
    second = transcribe_chunks(
        source,
        layout,
        settings,
        runner,
        end_seconds=25,
        progress=progress_events.append,
    )

    assert first["segments"] == second["segments"]
    assert len(runner.ffmpeg_commands) == first_runner_calls == 3
    assert backend.calls == first_backend_calls == 3
    assert [event["stage"] for event in progress_events].count("chunk_cached") == 3
    assert not list(layout.root.rglob("*.wav"))


def test_entry_adapter_uses_the_canonical_source_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    fingerprint, entry = layout.for_source(source)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)

    manifest = transcribe_chunks(
        source,
        entry,
        settings,
        runner,
        end_seconds=10,
    )

    assert manifest["fingerprint"] == fingerprint.cache_key


def test_compact_chunk_names_avoid_legacy_windows_max_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    legacy_name = (
        "chunk-0000-000000000000-000000014600-"
        "0123456789abcdef.json"
    )
    base_candidate = (
        tmp_path
        / "cache"
        / "entries"
        / ("f" * 64)
        / "transcript"
        / "chunks"
        / legacy_name
    )
    # Keep the synthetic WAV path below 260 while making the legacy JSON name
    # exceed it, matching the real 271-character benchmark failure.
    padding_length = max(1, 267 - len(str(base_candidate)))
    cache_dir = tmp_path / ("д" * padding_length) / "cache"
    settings = replace(_project_settings(tmp_path), cache_dir=cache_dir)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)
    _, entry = layout.for_source(source)
    legacy_path = entry.transcript_chunks_dir / legacy_name

    assert len(str(legacy_path)) > 260
    manifest = transcribe_chunks(
        source,
        layout,
        settings,
        runner,
        end_seconds=14.6,
    )

    chunk_files = list(entry.transcript_chunks_dir.glob("*.json"))
    assert manifest["status"] == "completed"
    assert len(chunk_files) == 2  # 10-second chunks with overlap.
    assert all(path.name.startswith("c") for path in chunk_files)
    assert all(len(path.name) <= 40 for path in chunk_files)
    assert all(len(str(path)) < 260 for path in chunk_files)


def test_source_change_invalidates_chunk_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)

    first = transcribe_chunks(source, layout, settings, runner, end_seconds=10)
    source.write_bytes(source.read_bytes() + b"-changed")
    second = transcribe_chunks(source, layout, settings, runner, end_seconds=10)

    assert first["fingerprint"] != second["fingerprint"]
    assert len(runner.ffmpeg_commands) == 2
    assert backend.calls == 2


def test_cancellation_publishes_partial_manifest_and_cleans_owned_wav(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)
    cancelled = False

    def cancel_check() -> bool:
        return cancelled

    def progress(payload: dict[str, Any]) -> None:
        nonlocal cancelled
        if payload["stage"] == "chunk_completed":
            cancelled = True

    with pytest.raises(TranscriptionCancelled, match="cancelled"):
        transcribe_chunks(
            source,
            layout,
            settings,
            runner,
            end_seconds=25,
            progress=progress,
            cancel_check=cancel_check,
        )

    _, entry = layout.for_source(source)
    manifest = layout.read_json(entry.transcript_manifest_path)
    assert manifest["status"] == "cancelled"
    assert manifest["processed_chunks"] == 1
    assert manifest["completed_chunks"] == 1
    assert manifest["failed_chunks"] == 0
    assert len(runner.ffmpeg_commands) == 1
    assert not list(entry.temp_dir.rglob("*.wav"))
    assert not list(entry.temp_dir.glob("tr-*"))


def test_end_omitted_uses_ffprobe_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    settings = _project_settings(tmp_path)
    layout = CacheLayout.from_settings(settings)
    runner = FakeRunner(duration_seconds=12.5)
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)

    manifest = transcribe_chunks(source, layout, settings, runner)

    assert manifest["end_seconds"] == 12.5
    assert runner.commands[0][0] == "ffprobe-test"
    assert "format=duration" in runner.commands[0]


def test_transcribe_chunks_rejects_invalid_path_range_and_chunk_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path)
    runner = FakeRunner()
    backend = FakeBackend()
    _install_backend(monkeypatch, backend)
    layout = CacheLayout(tmp_path / ".analysis-cache", project_root=tmp_path)

    with pytest.raises(FileNotFoundError):
        transcribe_chunks(
            tmp_path / "missing.mp4",
            layout,
            _project_settings(tmp_path),
            runner,
            end_seconds=10,
        )
    with pytest.raises(ValueError, match="start_seconds"):
        transcribe_chunks(
            source,
            layout,
            _project_settings(tmp_path),
            runner,
            start_seconds=-1,
            end_seconds=10,
        )
    with pytest.raises(ValueError, match="greater than start_seconds"):
        transcribe_chunks(
            source,
            layout,
            _project_settings(tmp_path),
            runner,
            start_seconds=10,
            end_seconds=10,
        )
    invalid_settings = _project_settings(
        tmp_path,
        chunk_seconds=10,
        overlap_seconds=10,
    )
    with pytest.raises(ValueError, match="smaller than chunk_seconds"):
        transcribe_chunks(
            source,
            layout,
            invalid_settings,
            runner,
            end_seconds=20,
        )

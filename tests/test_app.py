from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

from video_mcp import app
from video_mcp.cache import CacheLayout
from video_mcp.config import Settings
from video_mcp.media import MediaAnalyzer
from video_mcp.store import JobStore


class FakeJobs:
    def __init__(self) -> None:
        self.index_calls: list[dict[str, Any]] = []
        self.transcription_calls: list[dict[str, Any]] = []
        self.shutdown_calls = 0

    def start_index(self, path: str, **options: Any) -> dict[str, Any]:
        self.index_calls.append({"path": path, **options})
        return {"job_id": "index-job", "status": "queued"}

    def start_transcription(self, path: str, **options: Any) -> dict[str, Any]:
        self.transcription_calls.append({"path": path, **options})
        return {"job_id": "transcript-job", "status": "queued"}

    def get_status(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": "queued"}

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        del limit
        return []

    def cancel(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": "cancelled"}

    def shutdown(self, *, cancel_running: bool = True) -> None:
        assert cancel_running
        self.shutdown_calls += 1


class FakeRuntime:
    def __init__(self, project: Path, *, real_media: bool = False) -> None:
        self.settings = Settings(
            project_root=project,
            cache_dir=project / ".analysis-cache",
        )
        self.layout = CacheLayout.from_settings(self.settings)
        self.store = JobStore(self.layout.database_path, project_root=project)
        self.jobs = FakeJobs()
        self.media = (
            MediaAnalyzer(self.settings, self.layout)
            if real_media
            else object()
        )
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.jobs.shutdown(cancel_running=True)


def _project(tmp_path: Path) -> tuple[Path, Path, FakeRuntime]:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "Видео каталог" / "файл с пробелом.mp4"
    source.parent.mkdir()
    source.write_bytes(b"source fingerprint")
    return project, source.resolve(), FakeRuntime(project)


def _install_runtime(monkeypatch: Any, runtime: FakeRuntime) -> None:
    monkeypatch.setattr(app, "_runtime", runtime)


def _write_transcript(
    runtime: FakeRuntime,
    source: Path,
    segments: list[dict[str, Any]],
    *,
    failed_chunks: int = 0,
) -> Path:
    fingerprint, entry = runtime.layout.for_source(source)
    manifest = {
        "fingerprint": fingerprint.cache_key,
        "status": "partial" if failed_chunks else "completed",
        "failed_chunks": failed_chunks,
        "segments": segments,
    }
    runtime.layout.write_json(entry.transcript_manifest_path, manifest)
    return entry.transcript_manifest_path


def _tool_payload(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        wrapped = structured.get("result")
        return wrapped if isinstance(wrapped, dict) else structured
    for block in getattr(result, "content", []):
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("result"), dict):
                return parsed["result"]
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError("MCP tool returned no JSON object")


def test_list_videos_supports_unicode_and_ignores_generated_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIDEO_MCP_ALLOWED_ROOTS", str(tmp_path))
    root = tmp_path / "Исходники видео"
    nested = root / "Кириллица и пробелы"
    ignored = root / ".analysis-cache"
    nested.mkdir(parents=True)
    ignored.mkdir()
    first = nested / "ролик один.MP4"
    second = nested / "ролик два.mkv"
    first.write_bytes(b"1")
    second.write_bytes(b"22")
    (nested / "notes.txt").write_text("not a video", encoding="utf-8")
    (ignored / "generated.mp4").write_bytes(b"ignored")

    listed = app.list_videos(str(root), max_results=10)

    assert [item["name"] for item in listed] == sorted([first.name, second.name])
    assert all(Path(item["path"]).is_absolute() for item in listed)
    assert {item["name"]: item["size_bytes"] for item in listed} == {
        first.name: 1,
        second.name: 2,
    }
    assert app.list_videos(str(tmp_path / "missing")) == []


def test_transcript_and_search_are_range_and_payload_bounded(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)
    segments = [
        {
            "start_seconds": float(index * 5),
            "end_seconds": float(index * 5 + 4),
            "text": f"needle segment {index}",
        }
        for index in range(300)
    ]
    _write_transcript(runtime, source, segments, failed_chunks=1)

    transcript = app.get_transcript(
        str(source),
        start_seconds=0,
        end_seconds=9999,
        max_segments=9999,
    )
    assert transcript["indexed"] is True
    assert transcript["range"]["end_seconds"] == app.MAX_TRANSCRIPT_WINDOW_SECONDS
    assert transcript["segment_count"] == app.MAX_TRANSCRIPT_SEGMENTS
    assert transcript["truncated"] is True
    assert transcript["next_start_seconds"] is not None
    assert transcript["failed_chunks"] == 1

    searched = app.search_transcript(
        str(source),
        "  NEEDLE   ",
        start_seconds=20,
        end_seconds=80,
        limit=3,
    )
    assert searched["match_count_returned"] == 3
    assert searched["truncated"] is True
    assert all(20 <= item["end_seconds"] and item["start_seconds"] < 80 for item in searched["matches"])

    huge = "x" * (app.MAX_TRANSCRIPT_CHARACTERS + 5000) + " needle"
    _write_transcript(
        runtime,
        source,
        [{"start_seconds": 0.0, "end_seconds": 5.0, "text": huge}],
    )
    bounded_transcript = app.get_transcript(str(source), 0, 10)
    bounded_search = app.search_transcript(str(source), "needle", 0, 10)
    assert len(bounded_transcript["text"]) <= app.MAX_TRANSCRIPT_CHARACTERS
    assert bounded_transcript["contains_clipped_segment"] is True
    assert bounded_transcript["next_start_seconds"] is None
    assert bounded_transcript["continuation_unavailable_reason"] == "clipped_segment"
    assert sum(len(item["text"]) for item in bounded_search["matches"]) <= app.MAX_TRANSCRIPT_CHARACTERS
    assert "needle" in bounded_search["matches"][0]["text"].casefold()
    assert bounded_search["matches"][0]["text_snippet"] is True
    oversized_query = app.search_transcript(
        str(source),
        "q" * (app.MAX_SEARCH_QUERY_CHARACTERS + 1),
    )
    assert oversized_query["error_type"] == "ValueError"
    oversized_raw_query = app.search_transcript(
        str(source),
        " " * (app.MAX_SEARCH_QUERY_RAW_CHARACTERS + 1),
    )
    assert oversized_raw_query["error_type"] == "ValueError"


def test_transcript_cache_scan_is_bounded_across_many_range_manifests(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)
    _write_transcript(
        runtime,
        source,
        [{"start_seconds": 0.0, "end_seconds": 1.0, "text": "base"}],
    )
    fingerprint, entry = runtime.layout.for_source(source)
    ranges = entry.transcript_dir / "ranges"
    for index in range(8):
        runtime.layout.write_json(
            ranges / f"range-{index}" / "manifest.json",
            {
                "fingerprint": fingerprint.cache_key,
                "status": "completed",
                "failed_chunks": 0,
                "segments": [
                    {
                        "start_seconds": float(index + 2),
                        "end_seconds": float(index + 3),
                        "text": f"range {index}",
                    }
                ],
            },
        )

    monkeypatch.setattr(app, "MAX_TRANSCRIPT_MANIFESTS", 4)
    result = app.get_transcript(str(source), 0, 30)

    assert result["indexed"] is True
    assert result["manifest_scan_truncated"] is True
    assert result["manifests_loaded"] <= 4
    assert result["truncated"] is True


def test_transcript_segment_scan_has_a_hard_limit(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)
    _write_transcript(
        runtime,
        source,
        [
            {
                "start_seconds": float(index),
                "end_seconds": float(index + 0.5),
                "text": f"needle {index}",
            }
            for index in range(10)
        ],
    )

    monkeypatch.setattr(app, "MAX_TRANSCRIPT_SEGMENTS_SCANNED", 3)
    result = app.search_transcript(str(source), "needle", 0, 20)

    assert result["segments_scanned"] == 3
    assert result["truncated"] is True


def test_newest_manifest_segment_coverage_replaces_older_overlap(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)
    _write_transcript(
        runtime,
        source,
        [{"start_seconds": 10.0, "end_seconds": 15.0, "text": "old wording"}],
    )
    fingerprint, entry = runtime.layout.for_source(source)
    runtime.layout.write_json(
        entry.transcript_dir / "ranges" / "newer" / "manifest.json",
        {
            "fingerprint": fingerprint.cache_key,
            "created_at": "2026-08-24T20:00:00+00:00",
            "status": "completed",
            "failed_chunks": 0,
            "segments": [
                {
                    "start_seconds": 10.2,
                    "end_seconds": 14.8,
                    "text": "new wording",
                }
            ],
        },
    )

    transcript = app.get_transcript(str(source), 0, 30)
    old_search = app.search_transcript(str(source), "old", 0, 30)
    new_search = app.search_transcript(str(source), "new", 0, 30)

    assert [item["text"] for item in transcript["segments"]] == ["new wording"]
    assert old_search["matches"] == []
    assert [item["text"] for item in new_search["matches"]] == ["new wording"]
    assert transcript["manifest_precedence"] == "newest_segment_coverage"


def test_scene_and_audio_cache_reads_are_ranged_and_bounded(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)
    fingerprint, entry = runtime.layout.for_source(source)
    runtime.layout.write_json(
        entry.scene_index_path,
        {
            "fingerprint": fingerprint.cache_key,
            "method": "fake",
            "duration_seconds": 100,
            "samples": [
                {"timestamp_seconds": 5.0},
                {"timestamp_seconds": 15.0},
                {"timestamp_seconds": 25.0},
            ],
            "representative_timestamps": [5.0, 15.0, 25.0],
            "errors": [],
        },
    )
    runtime.layout.write_json(
        entry.audio_activity_path,
        {
            "status": "complete",
            "duration_seconds": 100,
            "summary": {"speech_seconds": 50},
            "loudness": {"mean_volume_db": -20},
            "silence_intervals": [
                {"start_seconds": 0.0, "end_seconds": 10.0},
                {"start_seconds": 30.0, "end_seconds": 40.0},
            ],
            "speech_intervals": [
                {"start_seconds": 10.0, "end_seconds": 30.0},
                {"start_seconds": 40.0, "end_seconds": 90.0},
            ],
            "activity_windows": [
                {"start_seconds": 12.0, "end_seconds": 13.0},
                {"start_seconds": 14.0, "end_seconds": 15.0},
            ],
            "errors": [],
        },
    )

    scene = app.get_scene_index(str(source), 10, 30, max_samples=1)
    assert scene["indexed"] is True
    assert len(scene["samples"]) == 1
    assert len(scene["representative_timestamps"]) == 1
    assert scene["truncated"] is True
    assert scene["range"] == {"start_seconds": 10.0, "end_seconds": 30.0}

    audio = app.get_audio_activity(str(source), 10, 35, max_windows=1)
    assert audio["indexed"] is True
    assert audio["summary"] == {"speech_seconds": 50}
    assert len(audio["activity_windows"]) == 1
    assert len(audio["silence_intervals"]) == 1
    assert len(audio["speech_intervals"]) == 1
    assert audio["truncated"] is True


def test_nonexistent_paths_return_structured_errors(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    runtime = FakeRuntime(project, real_media=True)
    _install_runtime(monkeypatch, runtime)
    missing = str(project / "нет такого.mp4")

    for response in (
        app.get_video_info(missing),
        app.get_scene_index(missing),
        app.get_audio_activity(missing),
        app.get_transcript(missing),
        app.search_transcript(missing, "query"),
    ):
        assert response["error_type"] == "FileNotFoundError"
        assert response["error"]


def test_background_aliases_delegate_without_doing_heavy_work(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _, source, runtime = _project(tmp_path)
    _install_runtime(monkeypatch, runtime)

    index = app.start_video_index(str(source), language="RU", transcribe=False)
    transcript = app.transcribe_video(
        str(source),
        language="EN",
        start_seconds=10,
        duration_seconds=30,
    )

    assert index == {"job_id": "index-job", "status": "queued"}
    assert runtime.jobs.index_calls == [
        {
            "path": str(source),
            "language": "RU",
            "transcribe": False,
            "force": False,
        }
    ]
    assert transcript["job_id"] == "transcript-job"
    assert "background worker" in transcript["message"]
    assert runtime.jobs.transcription_calls == [
        {
            "path": str(source),
            "start_seconds": 10.0,
            "end_seconds": 40.0,
            "language": "EN",
            "force": False,
        }
    ]


def test_shutdown_runtime_is_idempotent(tmp_path: Path, monkeypatch: Any) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    runtime = FakeRuntime(project)
    _install_runtime(monkeypatch, runtime)

    app.shutdown_runtime()
    app.shutdown_runtime()

    assert app._runtime is None
    assert runtime.shutdown_calls == 1
    assert runtime.jobs.shutdown_calls == 1


def test_real_mcp_stdio_discovers_tools_and_calls_status_and_info(
    synthetic_video: Path,
) -> None:
    server = Path(__file__).resolve().parents[1] / "server.py"
    isolated_cache = (
        server.parent / ".tmp" / f"stdio-cache-{uuid.uuid4().hex[:10]}"
    ).resolve()
    isolated_cache.mkdir(parents=True, exist_ok=True)
    stderr_path = synthetic_video.parent / "mcp-stderr.log"
    broken_video = synthetic_video.parent / "сломанный ffmpeg input.mp4"
    broken_video.write_bytes(b"not a video container")
    try:
        with stderr_path.open("w+", encoding="utf-8") as stderr_capture:

            async def exercise() -> tuple[
                list[str],
                dict[str, Any],
                dict[str, Any],
                dict[str, Any],
            ]:
                child_environment = {
                    "PATH": os.environ.get("PATH", ""),
                    "SystemRoot": os.environ.get("SystemRoot", "C:\\Windows"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "VIDEO_MCP_CACHE_DIR": str(isolated_cache),
                    "VIDEO_MCP_ALLOWED_ROOTS": str(synthetic_video.parent),
                }
                parameters = StdioServerParameters(
                    command=sys.executable,
                    args=["-B", "-X", "utf8", str(server)],
                    env=child_environment,
                    cwd=server.parent,
                )
                async with stdio_client(parameters, errlog=stderr_capture) as streams:
                    reader, writer = streams
                    async with ClientSession(reader, writer) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        failure_result = await session.call_tool(
                            "get_video_info",
                            {"path": str(broken_video)},
                        )
                        info_result = await session.call_tool(
                            "get_video_info",
                            {"path": str(synthetic_video)},
                        )
                        status_result = await session.call_tool("get_video_mcp_status", {})
                        return (
                            [tool.name for tool in listed.tools],
                            _tool_payload(failure_result),
                            _tool_payload(status_result),
                            _tool_payload(info_result),
                        )

            names, failure, status, info = asyncio.run(asyncio.wait_for(exercise(), 30))
            stderr_capture.flush()
            stderr_capture.seek(0)
            stderr_text = stderr_capture.read()
    finally:
        shutil.rmtree(isolated_cache, ignore_errors=True)

    expected = {
        "list_videos",
        "get_video_info",
        "get_video_frame",
        "get_video_contact_sheet",
        "start_video_index",
        "transcribe_video",
        "get_job_status",
        "list_jobs",
        "cancel_job",
        "get_scene_index",
        "get_audio_activity",
        "get_transcript",
        "search_transcript",
        "get_video_mcp_status",
    }
    expected.update({
        "start_audio_qa", "get_audio_qa", "compare_voice_takes",
        "get_video_quality_report", "start_voice_enhance",
        "get_voice_enhancement", "compare_audio_versions",
    })
    assert expected == set(names)
    assert failure["error_type"] == "MediaCommandError"
    assert status["status"] == "ready"
    assert Path(status["cache_dir"]).resolve() == isolated_cache
    assert status["python_version"].startswith("3.13")
    assert info["name"] == synthetic_video.name
    assert info["duration_seconds"] == pytest.approx(8.0, abs=0.2)
    assert "Traceback" not in stderr_text

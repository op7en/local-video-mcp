from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from video_mcp import app
from video_mcp.cache import CacheLayout, SourceFingerprint
from video_mcp.config import Settings
from video_mcp.jobs import JobManager
from video_mcp.media import MediaAnalyzer
from video_mcp.store import JobStore
from video_mcp.subprocesses import CommandResult, SubprocessRunner
from video_mcp.transcription import transcribe_chunks


class _RecordingRunner:
    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.delegate = SubprocessRunner(poll_interval_seconds=0.02)

    def run(self, argv: Any, **kwargs: Any) -> CommandResult:
        cmd = tuple(os.fspath(part) for part in argv)
        self.commands.append(cmd)
        return self.delegate.run(argv, **kwargs)


@pytest.mark.parametrize(
    "unsafe_path",
    (
        r"\\invalid.local\share\video.mp4",
        r"//invalid.local/share/video.mp4",
        r"\\.\PhysicalDrive0",
        r"\\.\pipe\testpipe",
        r"\\?\C:\Windows\System32\cmd.exe",
        r"C:\videos\CON.mp4",
        r"C:\videos\NUL",
        r"C:\videos\COM1.mkv",
        r"C:\videos\clip.mp4:hiddenstream",
    ),
)
def test_unc_and_device_paths_rejected_before_os_resolution(
    monkeypatch: pytest.MonkeyPatch,
    unsafe_path: str,
) -> None:
    resolve_called = False

    def spy_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
        nonlocal resolve_called
        resolve_called = True
        raise RuntimeError("Path.resolve must not be invoked on unsafe paths")

    monkeypatch.setattr(Path, "resolve", spy_resolve)

    with pytest.raises((PermissionError, ValueError)):
        SourceFingerprint.from_path(unsafe_path)

    assert not resolve_called, f"Path.resolve() was invoked on unsafe path: {unsafe_path}"


def test_allowed_source_roots_enforced_and_blocks_windows_junction(
    tmp_path: Path,
) -> None:
    project = (tmp_path / "project").resolve()
    allowed = (tmp_path / "allowed").resolve()
    secret = (tmp_path / "secret").resolve()
    project.mkdir()
    allowed.mkdir()
    secret.mkdir()

    ok_video = allowed / "inside.mp4"
    ok_video.write_bytes(b"ok")
    outside_video = secret / "private.mp4"
    outside_video.write_bytes(b"secret")

    settings = Settings.from_env(
        project,
        {"VIDEO_MCP_ALLOWED_ROOTS": str(allowed)},
    )
    layout = CacheLayout.from_settings(settings)
    analyzer = MediaAnalyzer(settings, layout)

    # Inside allowed root passes path guard (fails later only if probed, not guard).
    assert analyzer._source(ok_video) == ok_video

    # Direct outside path is rejected.
    with pytest.raises(PermissionError, match="VIDEO_MCP_ALLOWED_ROOTS"):
        analyzer._source(outside_video)

    # Windows directory junction inside allowed root pointing to secret folder
    # must be rejected after resolution.
    if os.name == "nt":
        junction = allowed / "escape_junction"
        created = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(secret)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert created.returncode == 0, created.stderr
        try:
            with pytest.raises(PermissionError, match="VIDEO_MCP_ALLOWED_ROOTS"):
                analyzer._source(junction / "private.mp4")
        finally:
            subprocess.run(
                ["cmd.exe", "/c", "rmdir", str(junction)],
                capture_output=True,
                check=False,
            )


def test_require_allowed_roots_rejects_when_empty(tmp_path: Path) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    sample = project / "clip.mp4"
    sample.write_bytes(b"data")

    settings = Settings.from_env(
        project,
        {},
    )
    layout = CacheLayout.from_settings(settings)
    analyzer = MediaAnalyzer(settings, layout)

    with pytest.raises(PermissionError, match="VIDEO_MCP_ALLOWED_ROOTS"):
        analyzer._source(sample)


def test_list_videos_enforces_allowed_roots_and_blocks_unc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    allowed = (tmp_path / "allowed").resolve()
    outside = (tmp_path / "outside").resolve()
    project.mkdir()
    allowed.mkdir()
    outside.mkdir()
    (allowed / "ok.mp4").write_bytes(b"1")
    (outside / "nope.mp4").write_bytes(b"2")

    settings = Settings.from_env(project, {"VIDEO_MCP_ALLOWED_ROOTS": str(allowed)})
    layout = CacheLayout.from_settings(settings)

    class _MinRuntime:
        def __init__(self) -> None:
            self.settings = settings
            self.layout = layout

    monkeypatch.setattr(app, "_runtime", _MinRuntime())

    assert [item["name"] for item in app.list_videos(str(allowed))] == ["ok.mp4"]
    assert app.list_videos(str(outside)) == []
    assert app.list_videos(r"\\invalid.local\share") == []


def test_ffmpeg_and_ffprobe_commands_include_protocol_whitelist_and_max_alloc(
    tmp_path: Path,
    ffmpeg_bin: str,
    synthetic_video: Path,
) -> None:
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
    runner = _RecordingRunner()
    analyzer = MediaAnalyzer(settings, layout, runner)

    analyzer.get_video_info(synthetic_video, force=True)
    analyzer.extract_frame(synthetic_video, 1.0, force=True)
    analyzer.analyze_audio(synthetic_video, force=True)

    assert len(runner.commands) >= 4
    for command in runner.commands:
        assert "-protocol_whitelist" in command, command
        wl_idx = command.index("-protocol_whitelist")
        assert command[wl_idx + 1] == "file", command
        assert "-max_alloc" in command, command
        if "-i" in command:
            assert wl_idx < command.index("-i"), command


def test_transcription_commands_include_protocol_whitelist_and_max_alloc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import video_mcp.transcription as tr

    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "sample.mp4"
    source.write_bytes(b"synthetic")
    settings = Settings(
        project_root=project,
        cache_dir=project / ".analysis-cache",
        transcription_chunk_seconds=10.0,
        transcription_overlap_seconds=1.0,
    )
    layout = CacheLayout.from_settings(settings)
    commands: list[list[str]] = []

    class _StubRunner:
        def run(self, argv: Any, **kwargs: Any) -> CommandResult:
            del kwargs
            cmd = [str(x) for x in argv]
            commands.append(cmd)
            if "-show_entries" in cmd:
                return CommandResult(tuple(cmd), 0, '{"format":{"duration":"5.0"}}', "", 0.01, None)
            out = Path(cmd[-1])
            # Write minimal valid 1-sample WAV via wave module
            import wave

            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 1600)
            return CommandResult(tuple(cmd), 0, "", "", 0.01, None)

    class _StubBackend:
        name = "fake-whisper"
        model_name = "base"

        def transcribe(self, audio_path: Path, language: str = "auto") -> dict[str, Any]:
            del audio_path, language
            return {"detected_language": "en", "segments": []}

    monkeypatch.setattr(tr, "create_backend", lambda s, d: _StubBackend())
    transcribe_chunks(source, layout, settings, _StubRunner())

    assert len(commands) == 2
    for cmd in commands:
        assert "-protocol_whitelist" in cmd
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        assert "-max_alloc" in cmd


def test_subprocess_and_worker_do_not_inherit_secret_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTROL_PLANE_API_KEY", "sk-super-secret-tunnel-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-openai-key")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")

    runner = SubprocessRunner(poll_interval_seconds=0.02)
    result = runner.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import os; print("
                "os.environ.get('CONTROL_PLANE_API_KEY',''),"
                "os.environ.get('OPENAI_API_KEY',''),"
                "os.environ.get('HF_TOKEN',''), sep='|')"
            ),
        ],
        timeout_seconds=5.0,
    )
    assert result.ok
    assert result.stdout.strip() == "||"

    # Also verify JobManager._spawn sanitizes worker environment.
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "video.mp4"
    source.write_bytes(b"video")
    env_dump = project / "worker-env.txt"
    settings = Settings(project_root=project, cache_dir=project / ".analysis-cache")
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)

    def dump_worker(job_id: str) -> list[str]:
        return [
            sys.executable,
            "-B",
            "-c",
            (
                "import os, pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text("
                "'|'.join([os.environ.get('CONTROL_PLANE_API_KEY',''),"
                "os.environ.get('OPENAI_API_KEY',''),"
                "os.environ.get('HF_TOKEN','')]), encoding='utf-8')"
            ),
            str(env_dump),
            job_id,
        ]

    manager = JobManager(
        settings,
        layout,
        store,
        worker_command_factory=dump_worker,
        scheduler_interval_seconds=0.02,
        recover_active_jobs=False,
    )
    try:
        manager.start_index(source, transcribe=False)
        import time

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not env_dump.exists():
            time.sleep(0.02)
        assert env_dump.exists()
        assert env_dump.read_text(encoding="utf-8") == "||"
    finally:
        manager.shutdown(cancel_running=True)


def test_language_and_job_id_argument_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (tmp_path / "project").resolve()
    project.mkdir()
    source = project / "clip.mp4"
    source.write_bytes(b"video")
    settings = Settings(project_root=project, cache_dir=project / ".analysis-cache")
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=project)
    manager = JobManager(
        settings,
        layout,
        store,
        scheduler_interval_seconds=0.05,
        recover_active_jobs=False,
    )
    manager.shutdown(cancel_running=False)

    class _RuntimeStub:
        def __init__(self) -> None:
            self.settings = settings
            self.layout = layout
            self.jobs = manager

    monkeypatch.setattr(app, "_runtime", _RuntimeStub())

    bad_lang = app.start_video_index(str(source), language="x" * 500)
    assert bad_lang["error_type"] == "ValueError"

    bad_lang2 = app.transcribe_video(str(source), language="en; rm -rf /")
    assert bad_lang2["error_type"] == "ValueError"

    bad_job = app.get_job_status("../etc/passwd")
    assert bad_job["error_type"] == "ValueError"

    bad_cancel = app.cancel_job("j" * 300)
    assert bad_cancel["error_type"] == "ValueError"


def test_cache_layout_ensure_safe_path_blocks_junction_escape(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows directory junction test")
    project = (tmp_path / "project").resolve()
    outside = (tmp_path / "outside").resolve()
    project.mkdir()
    outside.mkdir()
    layout = CacheLayout(project / ".analysis-cache", project_root=project)
    junction = layout.entries_dir / "escaped"
    created = subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert created.returncode == 0, created.stderr
    try:
        with pytest.raises(ValueError, match="inside the analysis cache"):
            layout.ensure_safe_path(junction / "evil.jpg")
    finally:
        subprocess.run(
            ["cmd.exe", "/c", "rmdir", str(junction)],
            capture_output=True,
            check=False,
        )

def test_source_symlink_is_rejected(tmp_path: Path) -> None:
    from video_mcp.security import validate_source_path

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "private.mp4"
    outside.write_bytes(b"synthetic fixture")
    link = allowed / "link.mp4"
    try:
        link.symlink_to(outside)
    except OSError as error:
        if os.name != "nt" or error.winerror != 1314:
            raise
        pytest.skip("Windows symbolic link privilege is unavailable")
    with pytest.raises(PermissionError, match="Links and reparse points"):
        validate_source_path(link, allowed_roots=(allowed,))


def test_unconfigured_source_is_rejected_without_inspecting_filesystem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from video_mcp.security import validate_source_path

    def unexpected_lstat(self: Path) -> None:
        pytest.fail("source path was inspected without configured roots")

    monkeypatch.setattr(Path, "lstat", unexpected_lstat)
    with pytest.raises(PermissionError, match="VIDEO_MCP_ALLOWED_ROOTS"):
        validate_source_path("clip.mp4", require_allowed_roots=True)

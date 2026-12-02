from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from video_mcp.config import Settings
from video_mcp import resources
from video_mcp.resources import (
    ResourceLimitError,
    apply_process_qos,
    check_resource_preflight,
    detect_power_state,
)
from video_mcp.subprocesses import SubprocessRunner


def test_detect_power_state_switches_to_eco_on_battery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resources, "read_battery_status", lambda: (True, 45.0))
    settings = Settings.from_env(
        tmp_path,
        {"VIDEO_MCP_POWER_POLICY": "auto", "MAX_INDEX_WORKERS": "4"},
    )
    state = detect_power_state(settings)
    assert state.on_battery is True
    assert state.effective_mode == "eco"
    assert state.max_heavy_workers == 1
    assert state.cpu_threads <= max(1, state.physical_cores // 2)


def test_detect_power_state_honors_performance_and_explicit_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resources, "read_battery_status", lambda: (False, 100.0))
    settings = Settings.from_env(
        tmp_path,
        {
            "VIDEO_MCP_POWER_POLICY": "auto",
            "VIDEO_MCP_CPU_THREADS": "3",
            "MAX_INDEX_WORKERS": "2",
        },
    )
    state = detect_power_state(settings)
    assert state.effective_mode == "performance"
    assert state.cpu_threads == 3
    assert state.max_heavy_workers == 2


def test_apply_process_qos_runs_safely_on_windows() -> None:
    # Run in a child python process so we don't lower the pytest host process priority.
    runner = SubprocessRunner(poll_interval_seconds=0.02)
    result = runner.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import json; from video_mcp.resources import apply_process_qos; "
                "print(json.dumps({'perf': apply_process_qos('performance'), "
                "'eco': apply_process_qos('eco')}))"
            ),
        ],
        timeout_seconds=10.0,
    )
    assert result.ok, result.stderr
    import json

    payload = json.loads(result.stdout)
    assert payload["perf"]["mode"] == "performance"
    assert payload["eco"]["mode"] == "eco"
    if os.name == "nt":
        assert payload["perf"]["applied"] is True
        assert payload["eco"]["applied"] is True


def test_resource_preflight_blocks_low_ram_and_low_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_vm = SimpleNamespace(available=128 * 1024 * 1024, total=16 * 1024**3)
    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: fake_vm,
    )
    with pytest.raises(ResourceLimitError, match="RAM"):
        check_resource_preflight(tmp_path, min_free_ram_mb=512, min_free_disk_mb=64)

    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4096 * 1024 * 1024, total=16 * 1024**3),
    )
    monkeypatch.setattr(
        resources.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(total=10**11, used=10**11 - 100 * 1024**2, free=100 * 1024**2),
    )
    with pytest.raises(ResourceLimitError, match="disk"):
        check_resource_preflight(tmp_path, min_free_ram_mb=512, min_free_disk_mb=512)


def test_subprocess_runner_caps_stdout_and_stderr_without_deadlock() -> None:
    runner = SubprocessRunner(poll_interval_seconds=0.02, max_output_bytes=8192)
    # Emit 256 KiB to stdout and 256 KiB to stderr (32x the cap!) with a marker at the tail.
    script = (
        "import sys; "
        "sys.stdout.buffer.write(b'A' * 262144 + b'TAIL_OUT'); sys.stdout.buffer.flush(); "
        "sys.stderr.buffer.write(b'B' * 262144 + b'TAIL_ERR'); sys.stderr.buffer.flush()"
    )
    result = runner.run([sys.executable, "-B", "-c", script], timeout_seconds=10.0)
    assert result.ok
    assert result.stdout_truncated is True
    assert result.stderr_truncated is True
    assert len(result.stdout.encode("utf-8")) <= 8192
    assert len(result.stderr.encode("utf-8")) <= 8192
    assert result.stdout.endswith("TAIL_OUT")
    assert result.stderr.endswith("TAIL_ERR")



def test_cache_cleanup_and_quota_never_delete_active_or_user_artifacts(
    tmp_path: Path,
) -> None:
    import os as _os
    import time
    from video_mcp.cache import CacheLayout

    project = (tmp_path / "project").resolve()
    project.mkdir()
    layout = CacheLayout(project / ".analysis-cache", project_root=project)

    active_key = "a" * 64
    inactive_key = "b" * 64
    active_entry = layout.entry(active_key)
    inactive_entry = layout.entry(inactive_key)

    # Plant old orphaned temp files in both active and inactive entries.
    old_time = time.time() - 7200
    active_tmp = active_entry.temp_dir / "tr-active.wav"
    inactive_tmp = inactive_entry.temp_dir / "tr-stale.wav"
    active_tmp.write_bytes(b"1" * 1024)
    inactive_tmp.write_bytes(b"2" * 2048)
    _os.utime(active_tmp, (old_time, old_time))
    _os.utime(inactive_tmp, (old_time, old_time))

    cleaned = layout.cleanup_orphaned_temp(
        active_cache_keys={active_key},
        min_age_seconds=3600.0,
    )
    assert cleaned["removed_files"] == 1
    assert active_tmp.exists(), "Active entry temp must not be removed"
    assert not inactive_tmp.exists(), "Stale inactive temp should be cleaned"

    # Plant disposable thumbnails and protected user artifacts (transcript + enhanced + models).
    thumb = inactive_entry.thumbnails_dir / "frame_0001.jpg"
    thumb.write_bytes(b"x" * (2 * 1024 * 1024))
    transcript = inactive_entry.transcript_manifest_path
    transcript.write_text('{"status": "completed"}', encoding="utf-8")
    enhanced_dir = inactive_entry.root / "enhanced"
    enhanced_dir.mkdir()
    enhanced_wav = enhanced_dir / "master.wav"
    enhanced_wav.write_bytes(b"y" * (2 * 1024 * 1024))
    model_file = layout.models_dir / "base.pt"
    model_file.write_bytes(b"m" * 1024)

    # Quota 1 MiB: disposable thumbnail is evicted, protected transcript/enhanced/models survive!
    quota = layout.enforce_disposable_quota(1, active_cache_keys={active_key})
    assert quota["evicted_files"] == 1
    assert not thumb.exists()
    assert transcript.exists(), "Protected transcript must NEVER be deleted by quota"
    assert enhanced_wav.exists(), "Protected user enhanced output must NEVER be deleted by quota"
    assert model_file.exists(), "Installed model weights must NEVER be deleted by quota"
    assert quota["quota_exceeded"] is True
    assert quota["warning"] == "cache_quota_exceeded_by_protected_artifacts"


def test_faster_whisper_supports_vad_word_timestamps_threads_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import ModuleType
    from video_mcp.transcription import FasterWhisperBackend, OpenAIWhisperBackend

    ctor_calls: list[dict[str, Any]] = []
    tr_calls: list[dict[str, Any]] = []

    class _Word:
        start = 0.1
        end = 0.4
        word = " hello"
        probability = 0.95

    class _Seg:
        start = 0.1
        end = 0.5
        text = " hello "
        avg_logprob = -0.25
        no_speech_prob = 0.02
        words = [_Word()]

    class _Model:
        def transcribe(self, audio: str, **kwargs: Any) -> tuple[Any, Any]:
            del audio
            tr_calls.append(kwargs)
            return iter([_Seg()]), SimpleNamespace(language="en")

    fake_mod = ModuleType("faster_whisper")
    fake_mod.WhisperModel = lambda name, **kw: (ctor_calls.append(kw) or _Model())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    backend = FasterWhisperBackend(
        "base",
        tmp_path / "models",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=True,
        vad_filter=True,
        word_timestamps=True,
    )
    out = backend.transcribe(tmp_path / "chunk.wav", language="en")
    assert ctor_calls[0]["cpu_threads"] == 2
    assert ctor_calls[0]["local_files_only"] is True
    assert ctor_calls[0]["compute_type"] == "int8"
    assert tr_calls[0]["vad_filter"] is True
    assert tr_calls[0]["word_timestamps"] is True
    assert out["segments"][0]["avg_logprob"] == -0.25
    assert out["segments"][0]["words"][0]["word"] == " hello"

    # Offline OpenAIWhisperBackend refuses to download missing weights.
    fake_openai = ModuleType("whisper")
    fake_openai.load_model = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not download"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisper", fake_openai)
    offline_openai = OpenAIWhisperBackend("base", tmp_path / "empty-models", local_files_only=True)
    with pytest.raises(RuntimeError, match="Offline mode"):
        offline_openai.transcribe(tmp_path / "chunk.wav")

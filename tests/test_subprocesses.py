from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import psutil
import pytest

from video_mcp.subprocesses import SubprocessRunner


def _successful_follow_up(runner: SubprocessRunner) -> None:
    result = runner.run(
        [sys.executable, "-c", "print('runner-still-alive')"],
        timeout_seconds=5.0,
    )
    assert result.ok
    assert result.stdout.strip() == "runner-still-alive"


def test_failed_ffmpeg_does_not_break_the_next_process(ffmpeg_bin: str) -> None:
    runner = SubprocessRunner(poll_interval_seconds=0.02)

    failed = runner.run(
        [ffmpeg_bin, "-nostdin", "-definitely-not-a-real-option"],
        timeout_seconds=5.0,
    )

    assert not failed.ok
    assert failed.returncode != 0
    assert not failed.timed_out
    assert not failed.cancelled
    assert failed.duration_seconds >= 0
    _successful_follow_up(runner)


def test_timeout_terminates_child_and_next_call_succeeds() -> None:
    runner = SubprocessRunner(
        poll_interval_seconds=0.02,
        terminate_grace_seconds=0.2,
    )

    timed_out = runner.run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.1,
    )

    assert not timed_out.ok
    assert timed_out.timed_out
    assert not timed_out.cancelled
    assert timed_out.duration_seconds < 5
    _successful_follow_up(runner)


def test_cancellation_terminates_child_and_next_call_succeeds() -> None:
    runner = SubprocessRunner(
        poll_interval_seconds=0.02,
        terminate_grace_seconds=0.2,
    )
    started = time.perf_counter()

    cancelled = runner.run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=5.0,
        cancel_requested=lambda: time.perf_counter() - started >= 0.1,
    )

    assert not cancelled.ok
    assert cancelled.cancelled
    assert not cancelled.timed_out
    assert cancelled.duration_seconds < 5
    _successful_follow_up(runner)


def test_runner_decodes_unicode_and_reports_peak_rss() -> None:
    runner = SubprocessRunner(poll_interval_seconds=0.02)

    result = runner.run(
        [
            sys.executable,
            "-c",
            (
                "import sys,time; x=bytearray(2_000_000); "
                "sys.stdout.buffer.write('Привет'.encode('utf-8')); time.sleep(.1)"
            ),
        ],
        timeout_seconds=5.0,
    )

    assert result.ok
    assert result.stdout.strip() == "Привет"
    assert result.peak_rss_bytes is None or result.peak_rss_bytes > 0
    assert result.elapsed_seconds == result.duration_seconds
    assert result.args == result.argv


@pytest.mark.parametrize("timeout", (math.nan, math.inf, -math.inf))
def test_runner_rejects_nonfinite_timeout(timeout: float) -> None:
    runner = SubprocessRunner()

    with pytest.raises(ValueError, match="timeout_seconds must be finite"):
        runner.run([sys.executable, "-c", "pass"], timeout_seconds=timeout)


@pytest.mark.parametrize("name", ("poll_interval_seconds", "terminate_grace_seconds"))
@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf))
def test_runner_rejects_nonfinite_lifecycle_settings(
    name: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match=rf"{name} must be finite"):
        SubprocessRunner(**{name: value})


def test_timeout_is_bounded_when_orphan_holds_output_pipes(tmp_path: Path) -> None:
    """An exited parent must not leave a live orphan holding its output pipe."""

    grandchild_pid_path = tmp_path / "grandchild.pid"
    grandchild_script = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='ascii'); "
        "time.sleep(10)"
    )
    parent_script = (
        "import subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', "
        "sys.argv[1], sys.argv[2]]); time.sleep(.3)"
    )
    runner = SubprocessRunner(
        poll_interval_seconds=0.02,
        terminate_grace_seconds=0.1,
    )
    started = time.perf_counter()
    result = runner.run(
        [
            sys.executable,
            "-c",
            parent_script,
            grandchild_script,
            str(grandchild_pid_path),
        ],
        timeout_seconds=1.0,
    )
    elapsed = time.perf_counter() - started
    grandchild_pid = int(grandchild_pid_path.read_text(encoding="ascii"))

    descendant_stopped = False
    try:
        grandchild = psutil.Process(grandchild_pid)
        grandchild.wait(timeout=2.0)
        descendant_stopped = True
    except psutil.NoSuchProcess:
        descendant_stopped = True
    except psutil.TimeoutExpired:
        # Failure-path hygiene only: a passing regression never reaches this
        # cleanup, so the assertion proves SubprocessRunner did the termination.
        try:
            grandchild.kill()
            grandchild.wait(timeout=3.0)
        except (psutil.Error, OSError):
            pass

    assert result.timed_out
    assert not result.ok
    assert elapsed < 3.0
    assert descendant_stopped, "SubprocessRunner left an orphan descendant alive"
    assert "output pipes remained open" not in result.stderr

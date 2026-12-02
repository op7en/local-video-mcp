#!/usr/bin/env python3
"""Read-only benchmark harness for Local Video MCP.

Source videos are only opened by ffprobe/ffmpeg.  Every generated artifact is
rooted below ``.analysis-cache/benchmarks`` in this project.  Whisper is never
loaded unless ``--transcribe-one-chunk`` is explicitly supplied.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_mcp.cache import CacheLayout, atomic_write_json  # noqa: E402
from video_mcp.config import Settings  # noqa: E402
from video_mcp.media import MediaAnalyzer  # noqa: E402
from video_mcp.subprocesses import (  # noqa: E402
    CancelCallback,
    CommandResult,
    SubprocessRunner,
)

try:  # psutil is already a project dependency, but keep reporting graceful.
    import psutil  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - minimal/manual installations only.
    psutil = None


BENCHMARK_ROOT = PROJECT_ROOT / ".analysis-cache" / "benchmarks"
MAX_TRANSCRIPTION_SECONDS = 180.0


def _bounded_error(error: BaseException, limit: int = 2000) -> str:
    message = " ".join(str(error).split()) or type(error).__name__
    return message if len(message) <= limit else message[: limit - 1] + "…"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _source_snapshot(source: Path) -> dict[str, int | str]:
    stat = source.stat()
    return {
        "path": str(source),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _same_snapshot(
    before: dict[str, int | str], after: dict[str, int | str]
) -> bool:
    return (
        before.get("path") == after.get("path")
        and before.get("size_bytes") == after.get("size_bytes")
        and before.get("mtime_ns") == after.get("mtime_ns")
    )


class BenchmarkRunner:
    """Capture bounded child metrics while delegating process safety."""

    def __init__(self) -> None:
        self.delegate = SubprocessRunner(poll_interval_seconds=0.05)
        self.records: list[dict[str, Any]] = []

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        timeout_seconds: float | None = None,
        cancel_requested: CancelCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
    ) -> CommandResult:
        command = [os.fspath(argument) for argument in argv]
        result = self.delegate.run(
            command,
            timeout_seconds=timeout_seconds,
            cancel_requested=cancel_requested,
            cwd=cwd,
        )
        record: dict[str, Any] = {
            "argv": command,
            "returncode": result.returncode,
            "duration_seconds": round(result.duration_seconds, 6),
            "peak_rss_bytes": result.peak_rss_bytes,
            "timed_out": result.timed_out,
            "cancelled": result.cancelled,
            "ok": result.ok,
        }
        if not result.ok:
            error = result.stderr.strip() or result.stdout.strip()
            record["error_tail"] = error[-1000:] if error else None
        self.records.append(record)
        return result


class _RssSampler:
    """Sample this benchmark process plus live descendants during one action."""

    def __init__(self, interval_seconds: float = 0.02) -> None:
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(
            target=self._loop,
            name="benchmark-rss-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        if psutil is None:
            return
        try:
            process = psutil.Process(os.getpid())
            processes = [process, *process.children(recursive=True)]
            rss = sum(candidate.memory_info().rss for candidate in processes)
        except (psutil.Error, OSError):
            return
        self.peak_rss_bytes = (
            rss if self.peak_rss_bytes is None else max(self.peak_rss_bytes, rss)
        )


def _measure_operation(
    runner: BenchmarkRunner,
    callback: Callable[[], Any],
) -> tuple[dict[str, Any], Any | None]:
    first_record = len(runner.records)
    sampler = _RssSampler()
    started = time.perf_counter()
    sampler.start()
    value: Any | None = None
    error: BaseException | None = None
    try:
        value = callback()
    except Exception as caught:
        error = caught
    finally:
        sampler.stop()
    wall_duration = time.perf_counter() - started
    child_records = runner.records[first_record:]
    child_peaks = [
        record["peak_rss_bytes"]
        for record in child_records
        if isinstance(record.get("peak_rss_bytes"), int)
    ]
    metrics: dict[str, Any] = {
        "success": error is None,
        "wall_duration_seconds": round(wall_duration, 6),
        "process_tree_peak_rss_bytes": sampler.peak_rss_bytes,
        "child_count": len(child_records),
        "child_duration_seconds": round(
            sum(float(record["duration_seconds"]) for record in child_records), 6
        ),
        "child_peak_rss_bytes": max(child_peaks) if child_peaks else None,
        "commands": child_records,
    }
    if error is not None:
        metrics["error_type"] = type(error).__name__
        metrics["error"] = _bounded_error(error)
    return metrics, value


def _artifact(path: Path, benchmark_root: Path) -> str:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(benchmark_root):
        raise RuntimeError(f"Benchmark artifact escaped its output root: {resolved}")
    return str(resolved)


def _fast_seek_summary(operation: dict[str, Any]) -> dict[str, Any]:
    commands = [
        record["argv"]
        for record in operation.get("commands", [])
        if "-frames:v" in record.get("argv", [])
    ]
    timestamps: list[float] = []
    ss_before_input = True
    for command in commands:
        try:
            ss_index = command.index("-ss")
            input_index = command.index("-i")
            timestamps.append(float(command[ss_index + 1]))
            ss_before_input = ss_before_input and ss_index < input_index
        except (ValueError, IndexError, TypeError):
            ss_before_input = False
    return {
        "frame_process_count": len(commands),
        "all_ss_before_i": ss_before_input,
        "timestamps_seconds": timestamps,
    }


def _benchmark_source(
    *,
    role: str,
    source_argument: Path,
    base_settings: Settings,
    run_dir: Path,
) -> dict[str, Any]:
    source = source_argument.expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"{role} input is not a file: {source}")

    before = _source_snapshot(source)
    role_cache = run_dir / role
    settings = replace(base_settings, cache_dir=role_cache)
    layout = CacheLayout.from_settings(settings)
    runner = BenchmarkRunner()
    analyzer = MediaAnalyzer(settings, layout, runner)
    result: dict[str, Any] = {
        "role": role,
        "source_before": before,
        "cache_root": str(role_cache),
        "operations": {},
    }

    info_metrics, info = _measure_operation(
        runner,
        lambda: analyzer.get_video_info(source, force=True),
    )
    result["operations"]["ffprobe_info"] = info_metrics
    if not info_metrics["success"] or not isinstance(info, dict):
        result["source_after"] = _source_snapshot(source)
        result["source_unchanged"] = _same_snapshot(
            before, result["source_after"]
        )
        result["success"] = False
        return result

    result["metadata"] = {
        key: info.get(key)
        for key in (
            "fingerprint",
            "name",
            "path",
            "size_bytes",
            "mtime_ns",
            "duration_seconds",
            "width",
            "height",
            "fps",
            "video_codec",
            "audio_codec",
            "has_audio",
        )
    }
    duration = float(info["duration_seconds"])
    offset_from_end = min(10.0, max(0.05, duration * 0.1))
    far_timestamp = max(0.0, duration - offset_from_end)
    result["far_seek_timestamp_seconds"] = round(far_timestamp, 6)

    frame_metrics, frame_path = _measure_operation(
        runner,
        lambda: analyzer.extract_frame(source, far_timestamp, force=True),
    )
    frame_metrics["fast_seek"] = _fast_seek_summary(frame_metrics)
    if isinstance(frame_path, Path):
        frame_metrics["artifact"] = _artifact(frame_path, run_dir)
    result["operations"]["far_seek_frame"] = frame_metrics

    sheet_metrics, sheet_path = _measure_operation(
        runner,
        lambda: analyzer.contact_sheet(
            source,
            start_seconds=0.0,
            end_seconds=duration,
            frame_count=12,
            columns=4,
            force=True,
        ),
    )
    sheet_metrics["fast_seek"] = _fast_seek_summary(sheet_metrics)
    if isinstance(sheet_path, Path):
        sheet_metrics["artifact"] = _artifact(sheet_path, run_dir)
    result["operations"]["contact_sheet_12"] = sheet_metrics

    after = _source_snapshot(source)
    result["source_after"] = after
    result["source_unchanged"] = _same_snapshot(before, after)
    result["success"] = bool(
        result["source_unchanged"]
        and all(
            operation.get("success")
            for operation in result["operations"].values()
        )
        and frame_metrics["fast_seek"]["frame_process_count"] == 1
        and frame_metrics["fast_seek"]["all_ss_before_i"]
        and sheet_metrics["fast_seek"]["frame_process_count"] == 12
        and sheet_metrics["fast_seek"]["all_ss_before_i"]
    )
    return result


def _synthetic_cancellation() -> dict[str, Any]:
    runner = BenchmarkRunner()
    cancel_started = time.perf_counter()
    cancelled = runner.run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=5.0,
        cancel_requested=lambda: time.perf_counter() - cancel_started >= 0.25,
    )
    follow_up = runner.run(
        [sys.executable, "-c", "pass"],
        timeout_seconds=5.0,
    )
    return {
        "kind": "synthetic_subprocess_job",
        "cancel_after_seconds": 0.25,
        "cancelled": cancelled.cancelled,
        "timed_out": cancelled.timed_out,
        "returncode": cancelled.returncode,
        "duration_seconds": round(cancelled.duration_seconds, 6),
        "peak_rss_bytes": cancelled.peak_rss_bytes,
        "follow_up_succeeded": follow_up.ok,
        "success": cancelled.cancelled and not cancelled.timed_out and follow_up.ok,
        "commands": runner.records,
    }


def _background_job_cancellation(
    *,
    base_settings: Settings,
    run_dir: Path,
) -> dict[str, Any]:
    """Measure cancellation through the same JobManager used by MCP tools."""

    from video_mcp.jobs import JobManager
    from video_mcp.store import JobStore

    job_root = run_dir / "cancellation-job"
    job_root.mkdir(parents=True, exist_ok=True)
    synthetic_source = job_root / "synthetic cancellation source.mp4"
    synthetic_source.write_bytes(b"benchmark-owned synthetic source")
    settings = replace(
        base_settings,
        cache_dir=job_root / "cache",
        job_cancel_grace_seconds=0.2,
        max_index_workers=1,
    )
    layout = CacheLayout.from_settings(settings)
    store = JobStore(layout.database_path, project_root=PROJECT_ROOT)

    def sleeping_worker(job_id: str) -> list[str]:
        return [
            sys.executable,
            "-B",
            "-c",
            "import time; time.sleep(30)",
            job_id,
        ]

    manager = JobManager(
        settings,
        layout,
        store,
        worker_command_factory=sleeping_worker,
        scheduler_interval_seconds=0.02,
        recover_active_jobs=False,
    )
    started_wall = time.perf_counter()
    pid: int | None = None
    observations: list[dict[str, Any]] = []
    try:
        started = manager.start_index(
            synthetic_source,
            transcribe=False,
            force=True,
        )
        request_duration = time.perf_counter() - started_wall
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            current = manager.get_status(str(started["job_id"]))
            observations.append(
                {
                    "status": current.get("status"),
                    "stage": current.get("stage"),
                    "progress": current.get("progress"),
                    "pid": current.get("pid"),
                }
            )
            if current.get("status") == "running" and isinstance(
                current.get("pid"), int
            ):
                pid = int(current["pid"])
                break
            time.sleep(0.02)
        if pid is None:
            raise RuntimeError("Background job did not reach running state")

        cancel_started = time.perf_counter()
        cancelled = manager.cancel(str(started["job_id"]))
        cancel_duration = time.perf_counter() - cancel_started
        process_alive = bool(psutil is not None and psutil.pid_exists(pid))
        manager_alive = manager._scheduler.is_alive()
        return {
            "kind": "job_manager_background_worker",
            "job_id": started["job_id"],
            "start_request_seconds": round(request_duration, 6),
            "cancel_request_seconds": round(cancel_duration, 6),
            "final_status": cancelled.get("status"),
            "cancel_requested": cancelled.get("cancel_requested"),
            "worker_pid": pid,
            "worker_alive_after_cancel": process_alive,
            "scheduler_alive_after_cancel": manager_alive,
            "observations": observations,
            "success": bool(
                cancelled.get("status") == "cancelled"
                and not process_alive
                and manager_alive
            ),
        }
    except Exception as error:
        return {
            "kind": "job_manager_background_worker",
            "success": False,
            "error_type": type(error).__name__,
            "error": _bounded_error(error),
            "observations": observations,
        }
    finally:
        manager.shutdown(cancel_running=True)


def _transcription_benchmark(
    *,
    role: str,
    source: Path,
    duration: float,
    start_seconds: float,
    requested_seconds: float,
    language: str,
    base_settings: Settings,
    run_dir: Path,
) -> dict[str, Any]:
    from video_mcp.transcription import transcribe_chunks

    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("--transcription-start must be a finite number >= 0")
    if not math.isfinite(requested_seconds) or requested_seconds <= 0:
        raise ValueError("--transcription-seconds must be a finite number > 0")
    maximum = min(
        MAX_TRANSCRIPTION_SECONDS,
        float(base_settings.transcription_chunk_seconds),
    )
    if requested_seconds > maximum:
        raise ValueError(
            f"--transcription-seconds must be <= {maximum:g}; benchmark permits one chunk"
        )
    if start_seconds >= duration:
        raise ValueError("--transcription-start is outside the selected video")
    end_seconds = min(duration, start_seconds + requested_seconds)
    if end_seconds <= start_seconds:
        raise ValueError("Selected transcription range is empty")

    transcription_cache = run_dir / f"transcription-{role}"
    settings = replace(base_settings, cache_dir=transcription_cache)
    layout = CacheLayout.from_settings(settings)
    _, entry = layout.for_source(source)
    runner = BenchmarkRunner()
    progress_events: list[dict[str, Any]] = []
    metrics, manifest = _measure_operation(
        runner,
        lambda: transcribe_chunks(
            source,
            entry,
            settings,
            runner,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            language=language,
            progress=lambda event: progress_events.append(dict(event)),
            # Keep model downloads in the normal short project-local model
            # cache.  Nesting Hugging Face blob names below the timestamped
            # benchmark run can cross legacy Windows MAX_PATH.
            model_dir_override=base_settings.whisper_model_dir,
        ),
    )
    summary: dict[str, Any] = {
        "requested": True,
        "role": role,
        "source": str(source),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "range_seconds": round(end_seconds - start_seconds, 6),
        "one_chunk_limit_seconds": maximum,
        "operation": metrics,
        "progress_events": progress_events,
    }
    if isinstance(manifest, dict):
        summary["manifest_summary"] = {
            key: manifest.get(key)
            for key in (
                "status",
                "backend",
                "model",
                "language_requested",
                "total_chunks",
                "completed_chunks",
                "processed_chunks",
                "failed_chunks",
            )
        }
        summary["manifest_path"] = str(entry.transcript_manifest_path)
        summary["success"] = bool(
            metrics["success"]
            and manifest.get("total_chunks") == 1
            and manifest.get("status") in {"completed", "partial"}
        )
    else:
        summary["success"] = False
    return summary


def _safe_role_benchmark(
    *,
    role: str,
    source: Path,
    settings: Settings,
    run_dir: Path,
) -> dict[str, Any]:
    try:
        return _benchmark_source(
            role=role,
            source_argument=source,
            base_settings=settings,
            run_dir=run_dir,
        )
    except Exception as error:
        return {
            "role": role,
            "source_argument": str(source),
            "success": False,
            "error_type": type(error).__name__,
            "error": _bounded_error(error),
        }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Local Video MCP using read-only source access. "
            "Artifacts are written only below .analysis-cache/benchmarks."
        )
    )
    parser.add_argument("--short", required=True, type=Path, help="short video")
    parser.add_argument("--long", required=True, type=Path, help="long video")
    parser.add_argument(
        "--skip-cancellation",
        action="store_true",
        help="skip the synthetic child-process cancellation measurement",
    )
    parser.add_argument(
        "--transcribe-one-chunk",
        choices=("short", "long"),
        default=None,
        help=(
            "explicitly run local Whisper on one bounded range; omitted by default"
        ),
    )
    parser.add_argument(
        "--transcription-start",
        type=float,
        default=0.0,
        help="start of the optional one-chunk transcription range",
    )
    parser.add_argument(
        "--transcription-seconds",
        type=float,
        default=60.0,
        help="length of optional transcription range (hard-capped to one chunk)",
    )
    parser.add_argument("--language", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    benchmark_root = BENCHMARK_ROOT.resolve(strict=False)
    if not benchmark_root.is_relative_to(PROJECT_ROOT):
        raise RuntimeError("Benchmark root escaped the project directory")
    benchmark_root.mkdir(parents=True, exist_ok=True)
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    run_dir = benchmark_root / run_id
    run_dir.mkdir(parents=False, exist_ok=False)
    report_path = run_dir / "benchmark.json"
    settings = Settings.from_env(PROJECT_ROOT)
    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": _utc_now(),
        "project_root": str(PROJECT_ROOT),
        "benchmark_root": str(benchmark_root),
        "whisper_default": "not_run",
        "inputs": {
            "short": str(arguments.short),
            "long": str(arguments.long),
        },
        "results": {},
    }
    atomic_write_json(report_path, report)

    short = _safe_role_benchmark(
        role="short",
        source=arguments.short,
        settings=settings,
        run_dir=run_dir,
    )
    report["results"]["short"] = short
    atomic_write_json(report_path, report)

    long = _safe_role_benchmark(
        role="long",
        source=arguments.long,
        settings=settings,
        run_dir=run_dir,
    )
    report["results"]["long"] = long
    atomic_write_json(report_path, report)

    if arguments.skip_cancellation:
        cancellation = {"skipped": True, "success": True}
    else:
        subprocess_cancellation = _synthetic_cancellation()
        job_cancellation = _background_job_cancellation(
            base_settings=settings,
            run_dir=run_dir,
        )
        cancellation = {
            "success": bool(
                subprocess_cancellation.get("success")
                and job_cancellation.get("success")
            ),
            "subprocess": subprocess_cancellation,
            "background_job": job_cancellation,
        }
    report["results"]["cancellation"] = cancellation

    if arguments.transcribe_one_chunk is None:
        transcription: dict[str, Any] = {
            "requested": False,
            "status": "not_run",
            "success": True,
            "note": "Whisper requires the explicit --transcribe-one-chunk flag",
        }
    else:
        selected = short if arguments.transcribe_one_chunk == "short" else long
        if not selected.get("success"):
            transcription = {
                "requested": True,
                "success": False,
                "error": "Selected source benchmark did not complete",
            }
        else:
            try:
                source = Path(str(selected["metadata"]["path"]))
                duration = float(selected["metadata"]["duration_seconds"])
                transcription = _transcription_benchmark(
                    role=arguments.transcribe_one_chunk,
                    source=source,
                    duration=duration,
                    start_seconds=arguments.transcription_start,
                    requested_seconds=arguments.transcription_seconds,
                    language=arguments.language,
                    base_settings=settings,
                    run_dir=run_dir,
                )
            except Exception as error:
                transcription = {
                    "requested": True,
                    "success": False,
                    "error_type": type(error).__name__,
                    "error": _bounded_error(error),
                }
    report["results"]["transcription"] = transcription
    report["finished_at"] = _utc_now()
    report["success"] = all(
        bool(report["results"][name].get("success"))
        for name in ("short", "long", "cancellation", "transcription")
    )
    atomic_write_json(report_path, report)

    summary = {
        "success": report["success"],
        "report": str(report_path),
        "short_success": short.get("success", False),
        "long_success": long.get("success", False),
        "cancellation_success": cancellation.get("success", False),
        "transcription_status": transcription.get("status")
        or (transcription.get("manifest_summary") or {}).get("status"),
    }
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

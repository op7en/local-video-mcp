from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Any

from .security import sanitize_subprocess_env

if os.name == "nt":
    from ctypes import wintypes

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class _WindowsJobObject:
    """Scoped Win32 Job Object for one child command (ffmpeg/ffprobe).

    Deliberately used only inside SubprocessRunner so worker orphan adoption by
    JobManager remains unaffected while child media processes are guaranteed to
    terminate atomically with their parent and report peak memory without
    polling CreateToolhelp32Snapshot.
    """

    def __init__(self) -> None:
        self._handle: int | None = None

    @classmethod
    def attach(cls, process: subprocess.Popen[Any]) -> _WindowsJobObject | None:
        if os.name != "nt":
            return None
        proc_handle = getattr(process, "_handle", None)
        if not proc_handle:
            return None
        job_handle = _kernel32.CreateJobObjectW(None, None)
        if not job_handle:
            return None
        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_set = _kernel32.SetInformationJobObject(
            job_handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok_set:
            _kernel32.CloseHandle(job_handle)
            return None
        ok_assign = _kernel32.AssignProcessToJobObject(
            job_handle, wintypes.HANDLE(int(proc_handle))
        )
        if not ok_assign:
            _kernel32.CloseHandle(job_handle)
            return None
        obj = cls()
        obj._handle = int(job_handle)
        return obj

    def peak_memory_bytes(self) -> int | None:
        if not self._handle:
            return None
        info = _JobObjectExtendedLimitInformation()
        returned = wintypes.DWORD(0)
        ok = _kernel32.QueryInformationJobObject(
            wintypes.HANDLE(self._handle),
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
            ctypes.byref(returned),
        )
        if not ok:
            return None
        peak = max(int(info.PeakJobMemoryUsed), int(info.PeakProcessMemoryUsed))
        return peak if peak > 0 else None

    def terminate(self, exit_code: int = 1) -> bool:
        if not self._handle:
            return False
        return bool(
            _kernel32.TerminateJobObject(
                wintypes.HANDLE(self._handle), wintypes.UINT(exit_code)
            )
        )

    def close(self) -> None:
        if self._handle:
            _kernel32.CloseHandle(wintypes.HANDLE(self._handle))
            self._handle = None

try:  # psutil is useful for metrics and recursive termination, but optional.
    import psutil  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised on minimal installations.
    psutil = None


CancelCallback = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Captured result of one child process.

    A timeout or cancellation is represented explicitly instead of being raised
    in the polling loop.  Callers can therefore persist partial job state before
    deciding how to surface the failure.
    """

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    peak_rss_bytes: int | None
    timed_out: bool = False
    cancelled: bool = False
    pid: int | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.cancelled

    @property
    def args(self) -> tuple[str, ...]:
        """Compatibility alias matching ``subprocess.CompletedProcess``."""

        return self.argv

    @property
    def elapsed_seconds(self) -> float:
        return self.duration_seconds


def _creation_flags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) | int(
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )


def _rss_with_children(pid: int) -> int | None:
    if psutil is None:
        return None
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
        return sum(process.memory_info().rss for process in processes)
    except (psutil.Error, OSError):
        return None


def _capture_descendants(pid: int, known: dict[int, object]) -> None:
    """Remember descendant Process objects while their parent is observable.

    Once a short-lived parent exits, its children may be re-parented and can no
    longer be rediscovered through ``Process(pid).children()``.  Keeping the
    original psutil objects lets cancellation still terminate those processes
    without relying on a PID that may later be reused.
    """

    if psutil is None:
        return
    try:
        parent = psutil.Process(pid)
        descendants = parent.children(recursive=True)
    except (psutil.Error, OSError):
        return
    for descendant in descendants:
        known.setdefault(descendant.pid, descendant)


def _wait_quietly(process: subprocess.Popen[str], timeout: float) -> bool:
    try:
        process.wait(timeout=max(0.0, timeout))
        return True
    except subprocess.TimeoutExpired:
        return False
    except OSError:
        return process.poll() is not None


def _output_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _communicate_after_termination(
    process: subprocess.Popen[str],
    *,
    timeout: float,
) -> tuple[str, str, bool]:
    """Drain output with two bounded attempts after process-tree termination.

    A descendant can outlive its direct parent and retain inherited stdout or
    stderr handles.  In that case even ``communicate()`` on an already-exited
    parent waits for EOF forever.  After two bounded attempts we return the
    available partial output with an explicit flag.

    On Windows ``communicate`` drains pipes in daemon reader threads.  Closing
    their ``TextIOWrapper`` from this thread can itself block on the wrapper's
    lock until the surviving descendant exits.  Therefore the final fallback
    deliberately leaves those daemon readers to observe EOF later and returns
    immediately with the partial buffers reported by ``TimeoutExpired``.
    """

    budget = max(0.05, min(float(timeout), 2.0))
    partial_stdout = ""
    partial_stderr = ""

    try:
        stdout, stderr = process.communicate(timeout=budget)
        return stdout or "", stderr or "", True
    except subprocess.TimeoutExpired as error:
        partial_stdout = _output_text(error.stdout)
        partial_stderr = _output_text(error.stderr)
    except (OSError, ValueError):
        # Closed or otherwise unusable pipes are reported as incomplete below.
        pass

    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
        _wait_quietly(process, budget)

    try:
        stdout, stderr = process.communicate(timeout=budget)
        return stdout or partial_stdout, stderr or partial_stderr, True
    except subprocess.TimeoutExpired as error:
        partial_stdout = _output_text(error.stdout) or partial_stdout
        partial_stderr = _output_text(error.stderr) or partial_stderr
    except (OSError, ValueError):
        pass

    _wait_quietly(process, budget)
    return partial_stdout, partial_stderr, False


def terminate_process_tree(
    process: subprocess.Popen[str],
    *,
    grace_seconds: float = 2.0,
    known_descendants: Sequence[object] | None = None,
) -> bool:
    """Best-effort recursive termination without invoking a shell.

    Return whether the direct child is confirmed stopped.  Descendant status is
    included when psutil can still observe the tree.
    """

    if psutil is not None:
        try:
            descendants_by_pid: dict[int, object] = {
                int(target.pid): target
                for target in known_descendants or ()
                if getattr(target, "pid", None) is not None
            }
            parent = None
            if process.poll() is None:
                parent = psutil.Process(process.pid)
                for descendant in parent.children(recursive=True):
                    descendants_by_pid.setdefault(descendant.pid, descendant)

            # A previously captured child can spawn another process after the
            # direct parent has exited.  Expand from every still-observable
            # captured node before sending termination signals.
            for target in tuple(descendants_by_pid.values()):
                try:
                    for descendant in target.children(recursive=True):
                        descendants_by_pid.setdefault(descendant.pid, descendant)
                except psutil.Error:
                    pass

            descendants = list(descendants_by_pid.values())
            targets = [*reversed(descendants)]
            if parent is not None:
                targets.append(parent)
            if not targets:
                return process.poll() is not None
            for target in targets:
                try:
                    target.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(targets, timeout=max(0.0, grace_seconds))
            for target in alive:
                try:
                    target.kill()
                except psutil.Error:
                    pass
            _, still_alive = psutil.wait_procs(
                alive,
                timeout=max(0.0, grace_seconds),
            )
            direct_stopped = _wait_quietly(process, grace_seconds)
            return direct_stopped and not still_alive
        except (psutil.Error, OSError):
            # Fall through to the dependency-free platform implementation.
            pass

    if os.name == "nt":
        if process.poll() is not None:
            return True
        # Popen.terminate() only targets the direct child on Windows.  Invoke
        # taskkill /T while the root PID is still alive so it can discover and
        # terminate descendants before the direct process disappears.
        try:
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(1.0, grace_seconds),
                check=False,
                shell=False,
                creationflags=_creation_flags(),
            )
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill()
            except OSError:
                pass
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass
        return _wait_quietly(process, grace_seconds)

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        try:
            process.terminate()
        except OSError:
            pass
    if _wait_quietly(process, grace_seconds):
        return True
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            process.kill()
        except OSError:
            pass
    return _wait_quietly(process, grace_seconds)


class _BoundedPipeReader:
    """Drain one binary pipe in a daemon thread while capping retained RAM.

    Retains the latest ``max_bytes`` (tail) so FFmpeg summary blocks and final
    errors remain available even when a damaged stream emits gigabytes of logs.
    """

    def __init__(self, stream: Any, max_bytes: int) -> None:
        self._stream = stream
        self._max_bytes = max(1024, int(max_bytes))
        self._buffer = bytearray()
        self.truncated = False
        self.done = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="video-mcp-pipe-drain",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(32768)
                if not chunk:
                    break
                if len(chunk) >= self._max_bytes:
                    self._buffer = bytearray(chunk[-self._max_bytes :])
                    self.truncated = True
                else:
                    self._buffer.extend(chunk)
                    excess = len(self._buffer) - self._max_bytes
                    if excess > 0:
                        del self._buffer[:excess]
                        self.truncated = True
        except (OSError, ValueError):
            pass
        finally:
            self.done.set()

    def join(self, timeout: float) -> bool:
        self._thread.join(timeout=max(0.05, float(timeout)))
        return not self._thread.is_alive()

    def text(self) -> str:
        return bytes(self._buffer).decode("utf-8", errors="replace")


class SubprocessRunner:
    """Run argv-only child processes with bounded lifetime, output, and cancellation."""

    def __init__(
        self,
        *,
        poll_interval_seconds: float = 0.1,
        terminate_grace_seconds: float = 2.0,
        max_output_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        poll_interval = float(poll_interval_seconds)
        terminate_grace = float(terminate_grace_seconds)
        if not math.isfinite(poll_interval):
            raise ValueError("poll_interval_seconds must be finite")
        if not math.isfinite(terminate_grace):
            raise ValueError("terminate_grace_seconds must be finite")
        self.poll_interval_seconds = max(0.02, poll_interval)
        self.terminate_grace_seconds = max(0.0, terminate_grace)
        self.max_output_bytes = max(4096, int(max_output_bytes))

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        timeout_seconds: float | None = None,
        cancel_requested: CancelCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        max_output_bytes: int | None = None,
    ) -> CommandResult:
        command = tuple(os.fspath(argument) for argument in argv)
        if not command:
            raise ValueError("argv must not be empty")
        timeout = None if timeout_seconds is None else float(timeout_seconds)
        if timeout is not None:
            if not math.isfinite(timeout):
                raise ValueError("timeout_seconds must be finite")
            if timeout < 0:
                raise ValueError("timeout_seconds must be >= 0")

        output_cap = (
            self.max_output_bytes
            if max_output_bytes is None
            else max(4096, int(max_output_bytes))
        )

        started = time.perf_counter()
        if cancel_requested is not None and _is_cancel_requested(cancel_requested):
            return CommandResult(
                argv=command,
                returncode=-1,
                stdout="",
                stderr="",
                duration_seconds=0.0,
                peak_rss_bytes=None,
                cancelled=True,
            )

        child_env = (
            dict(env) if env is not None else sanitize_subprocess_env()
        )
        popen_kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "shell": False,
            "cwd": Path(cwd) if cwd is not None else None,
            "env": child_env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = _creation_flags()
        else:
            popen_kwargs["start_new_session"] = True

        process = subprocess.Popen(list(command), **popen_kwargs)  # type: ignore[arg-type]
        stdout_reader = _BoundedPipeReader(process.stdout, output_cap)
        stderr_reader = _BoundedPipeReader(process.stderr, output_cap)
        job_object = _WindowsJobObject.attach(process)
        deadline = None if timeout is None else started + timeout
        known_descendants: dict[int, object] = {}
        last_psutil_sample = 0.0
        psutil_sample_interval = 0.5
        if job_object is None:
            _capture_descendants(process.pid, known_descendants)
            peak_rss = _rss_with_children(process.pid)
            last_psutil_sample = started
        else:
            peak_rss = job_object.peak_memory_bytes()
        timed_out = False
        cancelled = False
        pipes_closed = True
        tree_stopped = True

        def _stop_tree() -> bool:
            job_stopped = job_object.terminate() if job_object is not None else False
            stopped = terminate_process_tree(
                process,
                grace_seconds=self.terminate_grace_seconds,
                known_descendants=tuple(known_descendants.values()),
            )
            return job_stopped or stopped

        try:
            while True:
                now = time.perf_counter()
                if job_object is not None:
                    sample = job_object.peak_memory_bytes()
                    if sample is not None:
                        peak_rss = sample if peak_rss is None else max(peak_rss, sample)
                elif (now - last_psutil_sample) >= psutil_sample_interval:
                    last_psutil_sample = now
                    _capture_descendants(process.pid, known_descendants)
                    sample = _rss_with_children(process.pid)
                    if sample is not None:
                        peak_rss = sample if peak_rss is None else max(peak_rss, sample)

                if cancel_requested is not None and _is_cancel_requested(cancel_requested):
                    cancelled = True
                    tree_stopped = _stop_tree()
                    break

                now = time.perf_counter()
                if deadline is not None and now >= deadline:
                    timed_out = True
                    tree_stopped = _stop_tree()
                    break

                wait_seconds = self.poll_interval_seconds
                if deadline is not None:
                    wait_seconds = max(0.001, min(wait_seconds, deadline - now))
                if process.poll() is None:
                    try:
                        process.wait(timeout=wait_seconds)
                    except subprocess.TimeoutExpired:
                        continue
                if stdout_reader.done.wait(timeout=min(0.02, wait_seconds)) and stderr_reader.done.wait(timeout=min(0.02, wait_seconds)):
                    break
                # Parent exited but a descendant still holds inherited pipes;
                # wait up to the remaining slice so deadline/cancellation apply.
                stdout_reader.done.wait(timeout=wait_seconds)
                if stdout_reader.done.is_set() and stderr_reader.done.is_set():
                    break
        except BaseException:
            _stop_tree()
            drain_budget = max(0.1, min(self.terminate_grace_seconds, 2.0))
            stdout_reader.join(drain_budget)
            stderr_reader.join(drain_budget)
            raise
        finally:
            if job_object is not None:
                final_sample = job_object.peak_memory_bytes()
                if final_sample is not None:
                    peak_rss = (
                        final_sample if peak_rss is None else max(peak_rss, final_sample)
                    )
                job_object.close()

        drain_budget = max(0.2, min(self.terminate_grace_seconds, 2.0))
        out_closed = stdout_reader.join(drain_budget)
        err_closed = stderr_reader.join(drain_budget)
        pipes_closed = out_closed and err_closed
        if pipes_closed:
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

        stdout = stdout_reader.text()
        stderr = stderr_reader.text()
        if (cancelled or timed_out) and (not tree_stopped or not pipes_closed):
            stderr = _with_cleanup_warning(stderr)

        if job_object is None:
            sample = _rss_with_children(process.pid)
            if sample is not None:
                peak_rss = sample if peak_rss is None else max(peak_rss, sample)
        duration = time.perf_counter() - started
        return CommandResult(
            argv=command,
            returncode=process.returncode if process.returncode is not None else -1,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            peak_rss_bytes=peak_rss,
            timed_out=timed_out,
            cancelled=cancelled,
            pid=process.pid,
            stdout_truncated=stdout_reader.truncated,
            stderr_truncated=stderr_reader.truncated,
        )


def _is_cancel_requested(callback: CancelCallback) -> bool:
    return bool(callback())


def _with_cleanup_warning(stderr: str) -> str:
    warning = (
        "Subprocess tree or output pipes remained open after termination; "
        "captured output may be incomplete."
    )
    return f"{stderr.rstrip()}\n{warning}".lstrip()

"""CPU, RAM, disk, battery, and Windows EcoQoS resource management."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


class ResourceLimitError(RuntimeError):
    """Raised when available RAM or disk space is below safe thresholds."""

    def __init__(self, message: str, details: dict[str, Any]) -> None:
        self.details = details
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class PowerState:
    """Resolved runtime compute policy derived from battery state and settings."""

    policy: str
    on_battery: bool
    battery_percent: float | None
    effective_mode: str  # "eco" | "performance"
    physical_cores: int
    cpu_threads: int
    max_heavy_workers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "on_battery": self.on_battery,
            "battery_percent": self.battery_percent,
            "effective_mode": self.effective_mode,
            "physical_cores": self.physical_cores,
            "cpu_threads": self.cpu_threads,
            "max_heavy_workers": self.max_heavy_workers,
        }


def read_battery_status() -> tuple[bool, float | None]:
    """Return (on_battery, percent) without raising on desktop hardware."""

    if psutil is None:
        return False, None
    try:
        battery = psutil.sensors_battery()
    except (OSError, RuntimeError, AttributeError):
        return False, None
    if battery is None:
        return False, None
    plugged = getattr(battery, "power_plugged", None)
    percent = getattr(battery, "percent", None)
    on_battery = plugged is False
    pct = float(percent) if isinstance(percent, (int, float)) else None
    return on_battery, pct


def detect_power_state(settings: Any) -> PowerState:
    """Compute effective CPU thread count and worker concurrency for current power."""

    policy = str(getattr(settings, "power_policy", "auto")).strip().casefold()
    configured_threads = int(getattr(settings, "cpu_threads", 0))
    configured_workers = max(1, int(getattr(settings, "max_index_workers", 1)))

    physical_cores = 2
    if psutil is not None:
        try:
            detected = psutil.cpu_count(logical=False)
            if detected and detected > 0:
                physical_cores = int(detected)
        except OSError:
            pass
    else:
        logical = os.cpu_count() or 2
        physical_cores = max(1, logical // 2)

    on_battery, battery_percent = read_battery_status()
    eco_active = policy == "eco" or (policy == "auto" and on_battery)
    effective_mode = "eco" if eco_active else "performance"

    if eco_active:
        eco_cap = max(1, physical_cores // 2)
        cpu_threads = min(configured_threads, eco_cap) if configured_threads > 0 else eco_cap
        max_heavy_workers = 1
    else:
        cpu_threads = configured_threads if configured_threads > 0 else max(1, physical_cores)
        max_heavy_workers = configured_workers

    return PowerState(
        policy=policy,
        on_battery=on_battery,
        battery_percent=battery_percent,
        effective_mode=effective_mode,
        physical_cores=physical_cores,
        cpu_threads=max(1, cpu_threads),
        max_heavy_workers=max(1, max_heavy_workers),
    )


def apply_process_qos(mode: str) -> dict[str, Any]:
    """Apply Windows process priority and Win11 EcoQoS with safe fallback.

    Never raises on unsupported OS builds or restricted tokens.
    """

    if os.name != "nt":
        return {
            "applied": False,
            "mode": mode,
            "eco_qos": False,
            "priority": "default",
            "fallback_reason": "non_windows_platform",
        }

    from ctypes import wintypes

    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
    IDLE_PRIORITY_CLASS = 0x00000040
    PROCESS_POWER_THROTTLING = 4
    PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1

    class _ProcessPowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL

    handle = kernel32.GetCurrentProcess()
    target_priority = (
        IDLE_PRIORITY_CLASS if mode == "eco" else BELOW_NORMAL_PRIORITY_CLASS
    )
    priority_name = "idle" if mode == "eco" else "below_normal"
    priority_ok = bool(kernel32.SetPriorityClass(handle, target_priority))

    eco_ok = False
    fallback_reason: str | None = None
    if mode == "eco":
        try:
            set_proc_info = kernel32.SetProcessInformation
            set_proc_info.argtypes = [
                wintypes.HANDLE,
                wintypes.INT,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            set_proc_info.restype = wintypes.BOOL
            state = _ProcessPowerThrottlingState(
                Version=PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            )
            eco_ok = bool(
                set_proc_info(
                    handle,
                    PROCESS_POWER_THROTTLING,
                    ctypes.byref(state),
                    ctypes.sizeof(state),
                )
            )
            if not eco_ok:
                fallback_reason = f"SetProcessInformation_error_{ctypes.get_last_error()}"
        except (AttributeError, OSError) as error:
            fallback_reason = f"eco_qos_unavailable:{type(error).__name__}"

    return {
        "applied": priority_ok or eco_ok,
        "mode": mode,
        "priority": priority_name if priority_ok else "unchanged",
        "eco_qos": eco_ok,
        "fallback_reason": fallback_reason,
    }


def check_resource_preflight(
    cache_dir: Path,
    *,
    min_free_ram_mb: int,
    min_free_disk_mb: int,
) -> dict[str, Any]:
    """Verify available RAM and disk space before starting heavy work."""

    available_ram_mb: float | None = None
    total_ram_mb: float | None = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            available_ram_mb = round(vm.available / (1024 * 1024), 2)
            total_ram_mb = round(vm.total / (1024 * 1024), 2)
        except OSError:
            pass

    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_disk_mb = round(usage.free / (1024 * 1024), 2)

    details: dict[str, Any] = {
        "available_ram_mb": available_ram_mb,
        "total_ram_mb": total_ram_mb,
        "min_free_ram_mb": int(min_free_ram_mb),
        "free_disk_mb": free_disk_mb,
        "min_free_disk_mb": int(min_free_disk_mb),
    }

    violations: list[str] = []
    if available_ram_mb is not None and available_ram_mb < float(min_free_ram_mb):
        violations.append(
            f"available RAM {available_ram_mb:.0f} MiB < minimum {min_free_ram_mb} MiB"
        )
    if free_disk_mb < float(min_free_disk_mb):
        violations.append(
            f"free disk {free_disk_mb:.0f} MiB < minimum {min_free_disk_mb} MiB"
        )
    if violations:
        details["violations"] = violations
        raise ResourceLimitError(
            "Insufficient system resources for heavy job: " + "; ".join(violations),
            details,
        )
    return details

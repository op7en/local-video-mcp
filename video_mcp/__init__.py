"""Core building blocks for the Local Video MCP server.

The package deliberately keeps cache and job-state primitives independent from
the MCP transport so they can also be exercised by workers and tests.
"""

from .cache import (
    CacheEntryPaths,
    CacheLayout,
    SourceFingerprint,
    atomic_write_json,
    read_json,
)
from .config import Settings
from .store import ACTIVE_STATUSES, TERMINAL_STATUSES, JobRecord, JobStore

__all__ = [
    "ACTIVE_STATUSES",
    "TERMINAL_STATUSES",
    "CacheEntryPaths",
    "CacheLayout",
    "JobRecord",
    "JobStore",
    "Settings",
    "SourceFingerprint",
    "atomic_write_json",
    "read_json",
]

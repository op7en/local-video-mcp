"""Persistent, process-safe background job state backed by SQLite."""

from __future__ import annotations

import json
import hashlib
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping


ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
TERMINAL_STATUSES = frozenset(
    {"cancelled", "completed", "completed_with_errors", "failed", "interrupted"}
)
ALL_STATUSES = ACTIVE_STATUSES | TERMINAL_STATUSES


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _utc_after(seconds: float) -> str:
    """Return a sortable UTC timestamp ``seconds`` in the future."""

    return (
        (datetime.now(timezone.utc) + timedelta(seconds=max(0.0, float(seconds))))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _semantic_key(options: Mapping[str, Any] | None) -> str:
    """Hash artifact semantics while excluding the invocation-only force flag."""

    semantic = {
        key: value for key, value in dict(options or {}).items() if key != "force"
    }
    return hashlib.sha256(_json_dump(semantic).encode("utf-8")).hexdigest()


def _json_load(value: str | None, default: Any) -> Any:
    if value is None:
        return default
    return json.loads(value)


def _validate_progress(value: float) -> float:
    progress = float(value)
    if not 0.0 <= progress <= 100.0:
        raise ValueError("progress must be between 0 and 100")
    return progress


def _validate_count(value: int, name: str) -> int:
    count = int(value)
    if count < 0:
        raise ValueError(f"{name} must be >= 0")
    return count


@dataclass(frozen=True, slots=True)
class JobRecord:
    """Immutable view of one persisted indexing job."""

    job_id: str
    cache_key: str
    source: str
    mode: str
    status: str
    stage: str
    progress: float
    pid: int | None
    owner_id: str | None
    lease_expires_at: str | None
    cancel_requested: bool
    cached: bool
    chunks_total: int
    chunks_done: int
    chunks_failed: int
    error: str | None
    options: dict[str, Any]
    result: Any
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe MCP response payload."""

        return {
            "job_id": self.job_id,
            "cache_key": self.cache_key,
            "source": self.source,
            "mode": self.mode,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "pid": self.pid,
            "owner_id": self.owner_id,
            "lease_expires_at": self.lease_expires_at,
            "cancel_requested": self.cancel_requested,
            "cached": self.cached,
            "chunks_total": self.chunks_total,
            "chunks_done": self.chunks_done,
            "chunks_failed": self.chunks_failed,
            "error": self.error,
            "options": self.options,
            "result": self.result,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobStore:
    """SQLite repository that opens a fresh connection for every operation."""

    _UPDATABLE_FIELDS = frozenset(
        {
            "status",
            "stage",
            "progress",
            "pid",
            "owner_id",
            "lease_expires_at",
            "cancel_requested",
            "cached",
            "chunks_total",
            "chunks_done",
            "chunks_failed",
            "error",
            "options",
            "result",
            "started_at",
            "finished_at",
        }
    )

    def __init__(
        self,
        database_path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
        project_root: str | Path | None = None,
    ) -> None:
        if busy_timeout_ms < 1:
            raise ValueError("busy_timeout_ms must be >= 1")
        project = (
            Path(project_root).resolve(strict=False)
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )
        candidate = Path(database_path)
        if not candidate.is_absolute():
            candidate = project / candidate
        candidate = candidate.resolve(strict=False)
        if not candidate.is_relative_to(project):
            raise ValueError("Job database must remain inside the project directory")

        self.database_path = candidate
        self.busy_timeout_ms = int(busy_timeout_ms)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=self.busy_timeout_ms / 1000.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield one transaction-scoped connection and always close it."""

        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0,
                    pid INTEGER,
                    owner_id TEXT,
                    lease_expires_at TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    cached INTEGER NOT NULL DEFAULT 0,
                    chunks_total INTEGER NOT NULL DEFAULT 0,
                    chunks_done INTEGER NOT NULL DEFAULT 0,
                    chunks_failed INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    options_json TEXT NOT NULL DEFAULT '{}',
                    semantic_key TEXT NOT NULL DEFAULT '',
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS jobs_cache_status_idx
                ON jobs (cache_key, mode, status, updated_at DESC);

                CREATE INDEX IF NOT EXISTS jobs_status_updated_idx
                ON jobs (status, updated_at DESC);
                """
            )
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
            }
            missing_columns = [
                col
                for col in ("owner_id", "lease_expires_at", "semantic_key")
                if col not in columns
            ]
            if missing_columns:
                self._backup_before_migration(connection)
            if "owner_id" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN owner_id TEXT")
            if "lease_expires_at" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN lease_expires_at TEXT")
            if "semantic_key" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN semantic_key TEXT NOT NULL DEFAULT ''"
                )
            rows = connection.execute(
                "SELECT job_id, options_json FROM jobs WHERE semantic_key = ''"
            ).fetchall()
            for row in rows:
                try:
                    options = dict(_json_load(row["options_json"], {}))
                except (TypeError, ValueError, json.JSONDecodeError):
                    options = {}
                connection.execute(
                    "UPDATE jobs SET semantic_key = ? WHERE job_id = ?",
                    (_semantic_key(options), str(row["job_id"])),
                )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS jobs_semantic_status_idx
                ON jobs (cache_key, mode, semantic_key, status, updated_at DESC)
                """
            )
            connection.execute("PRAGMA user_version = 1")

    def _backup_before_migration(self, connection: sqlite3.Connection) -> Path:
        """Create a consistent SQLite backup before running schema migrations."""

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.database_path.with_name(
            f"{self.database_path.name}.bak-{stamp}-{uuid.uuid4().hex[:6]}"
        )
        backup_conn = sqlite3.connect(backup_path)
        try:
            connection.backup(backup_conn)
        finally:
            backup_conn.close()
        return backup_path

    @staticmethod
    def _from_row(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            cache_key=str(row["cache_key"]),
            source=str(row["source"]),
            mode=str(row["mode"]),
            status=str(row["status"]),
            stage=str(row["stage"]),
            progress=float(row["progress"]),
            pid=int(row["pid"]) if row["pid"] is not None else None,
            owner_id=str(row["owner_id"]) if row["owner_id"] else None,
            lease_expires_at=(
                str(row["lease_expires_at"]) if row["lease_expires_at"] else None
            ),
            cancel_requested=bool(row["cancel_requested"]),
            cached=bool(row["cached"]),
            chunks_total=int(row["chunks_total"]),
            chunks_done=int(row["chunks_done"]),
            chunks_failed=int(row["chunks_failed"]),
            error=str(row["error"]) if row["error"] is not None else None,
            options=dict(_json_load(row["options_json"], {})),
            result=_json_load(row["result_json"], None),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            started_at=(str(row["started_at"]) if row["started_at"] else None),
            finished_at=(str(row["finished_at"]) if row["finished_at"] else None),
        )

    def create(
        self,
        cache_key: str,
        source: str | Path,
        *,
        mode: str = "full",
        options: Mapping[str, Any] | None = None,
        job_id: str | None = None,
        status: str = "queued",
        stage: str = "queued",
        cached: bool = False,
        progress: float = 0.0,
        chunks_total: int = 0,
        owner_id: str | None = None,
        lease_seconds: float | None = None,
    ) -> JobRecord:
        """Persist and return a new job."""

        if not cache_key:
            raise ValueError("cache_key must not be empty")
        if not mode:
            raise ValueError("mode must not be empty")
        if status not in ALL_STATUSES:
            raise ValueError(f"Unsupported job status: {status}")
        identifier = job_id or str(uuid.uuid4())
        now = _utc_now()
        normalized_progress = _validate_progress(progress)
        if status in {"completed", "completed_with_errors"}:
            normalized_progress = 100.0
        started_at = now if status in {"running", "cancelling"} else None
        finished_at = now if status in TERMINAL_STATUSES else None
        normalized_source = str(Path(source).resolve(strict=False))
        normalized_owner = str(owner_id) if owner_id else None
        lease_expires_at = (
            _utc_after(lease_seconds)
            if normalized_owner is not None and lease_seconds is not None
            else None
        )
        normalized_options = dict(options or {})

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, cache_key, source, mode, status, stage, progress,
                    pid, owner_id, lease_expires_at, cancel_requested, cached,
                    chunks_total, chunks_done, chunks_failed, error, options_json,
                    semantic_key, result_json, created_at, updated_at, started_at,
                    finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, ?, ?, 0, 0, NULL,
                          ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    identifier,
                    cache_key,
                    normalized_source,
                    mode,
                    status,
                    stage,
                    normalized_progress,
                    normalized_owner,
                    lease_expires_at,
                    int(bool(cached)),
                    _validate_count(chunks_total, "chunks_total"),
                    _json_dump(normalized_options),
                    _semantic_key(normalized_options),
                    now,
                    now,
                    started_at,
                    finished_at,
                ),
            )
        record = self.get(identifier)
        if record is None:  # pragma: no cover - guarded by the INSERT above
            raise RuntimeError("Created job could not be read back")
        return record

    def get(self, job_id: str) -> JobRecord | None:
        """Return one job or ``None`` when the identifier is unknown."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def create_or_get_active(
        self,
        cache_key: str,
        source: str | Path,
        *,
        mode: str,
        options: Mapping[str, Any],
        owner_id: str,
        lease_seconds: float,
    ) -> tuple[JobRecord, bool]:
        """Atomically reuse an identical active job or create a queued one.

        ``BEGIN IMMEDIATE`` serializes the select/insert pair across MCP server
        processes, avoiding duplicate workers for one semantic request.
        """

        if not cache_key or not mode or not owner_id:
            raise ValueError("cache_key, mode, and owner_id must not be empty")
        normalized_options = dict(options)
        semantic_key = _semantic_key(normalized_options)
        normalized_source = str(Path(source).resolve(strict=False))
        now = _utc_now()
        lease_expires_at = _utc_after(lease_seconds)
        identifier = str(uuid.uuid4())
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"""
                SELECT * FROM jobs
                WHERE cache_key = ? AND mode = ? AND semantic_key = ?
                  AND status IN ({placeholders})
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (cache_key, mode, semantic_key, *sorted(ACTIVE_STATUSES)),
            ).fetchone()
            if row is not None:
                return self._from_row(row), True
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, cache_key, source, mode, status, stage, progress,
                    pid, owner_id, lease_expires_at, cancel_requested, cached,
                    chunks_total, chunks_done, chunks_failed, error, options_json,
                    semantic_key, result_json, created_at, updated_at, started_at,
                    finished_at
                ) VALUES (?, ?, ?, ?, 'queued', 'queued', 0, NULL, ?, ?, 0, 0,
                          0, 0, 0, NULL, ?, ?, NULL, ?, ?, NULL, NULL)
                """,
                (
                    identifier,
                    cache_key,
                    normalized_source,
                    mode,
                    owner_id,
                    lease_expires_at,
                    _json_dump(normalized_options),
                    semantic_key,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (identifier,)
            ).fetchone()
            if row is None:  # pragma: no cover - guarded by INSERT
                raise RuntimeError("Created job could not be read back")
            return self._from_row(row), False

    def update(self, job_id: str, **changes: Any) -> JobRecord:
        """Atomically update an allow-listed subset of mutable job fields."""

        unsupported = set(changes) - self._UPDATABLE_FIELDS
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"Unsupported job fields: {names}")
        if not changes:
            record = self.get(job_id)
            if record is None:
                raise KeyError(job_id)
            return record

        normalized = dict(changes)
        if "status" in normalized and normalized["status"] not in ALL_STATUSES:
            raise ValueError(f"Unsupported job status: {normalized['status']}")
        if "progress" in normalized:
            normalized["progress"] = _validate_progress(normalized["progress"])
        for field in ("chunks_total", "chunks_done", "chunks_failed"):
            if field in normalized:
                normalized[field] = _validate_count(normalized[field], field)
        if "pid" in normalized and normalized["pid"] is not None:
            normalized["pid"] = int(normalized["pid"])
            if normalized["pid"] <= 0:
                raise ValueError("pid must be positive")
        if "owner_id" in normalized and normalized["owner_id"] is not None:
            normalized["owner_id"] = str(normalized["owner_id"])
            if not normalized["owner_id"]:
                raise ValueError("owner_id must not be empty")
        if "lease_expires_at" in normalized and normalized["lease_expires_at"] is not None:
            normalized["lease_expires_at"] = str(normalized["lease_expires_at"])
        for field in ("cancel_requested", "cached"):
            if field in normalized:
                normalized[field] = int(bool(normalized[field]))
        if "options" in normalized:
            options = dict(normalized.pop("options") or {})
            normalized["options_json"] = _json_dump(options)
            normalized["semantic_key"] = _semantic_key(options)
        if "result" in normalized:
            result = normalized.pop("result")
            normalized["result_json"] = None if result is None else _json_dump(result)

        now = _utc_now()
        requested_status = normalized.get("status")
        if requested_status in {"completed", "completed_with_errors"}:
            normalized.setdefault("progress", 100.0)
        if requested_status in TERMINAL_STATUSES:
            normalized.setdefault("finished_at", now)
            normalized.setdefault("pid", None)
        normalized["updated_at"] = now

        with self._connection() as connection:
            existing = connection.execute(
                "SELECT started_at FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if existing is None:
                raise KeyError(job_id)
            if (
                requested_status in {"running", "cancelling"}
                and existing["started_at"] is None
            ):
                normalized.setdefault("started_at", now)

            assignments = ", ".join(f"{name} = ?" for name in normalized)
            values = list(normalized.values())
            values.append(job_id)
            cursor = connection.execute(
                f"UPDATE jobs SET {assignments} WHERE job_id = ?",  # noqa: S608
                values,
            )
            if cursor.rowcount != 1:
                raise KeyError(job_id)

        record = self.get(job_id)
        if record is None:  # pragma: no cover - guarded by rowcount
            raise KeyError(job_id)
        return record

    def update_if_active(
        self,
        job_id: str,
        *,
        allow_when_cancelling: bool = False,
        **changes: Any,
    ) -> JobRecord | None:
        """Atomically update a job only while it remains in an active state.

        Prevents stale worker updates from resurrecting or overwriting already
        terminal rows (such as ``cancelled``).  When ``allow_when_cancelling``
        is false, rows with ``cancel_requested = 1`` are also rejected.
        """

        unsupported = set(changes) - self._UPDATABLE_FIELDS
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"Unsupported job fields: {names}")
        if not changes:
            record = self.get(job_id)
            if record is None or record.status not in ACTIVE_STATUSES:
                return None
            if not allow_when_cancelling and record.cancel_requested:
                return None
            return record

        normalized = dict(changes)
        if "status" in normalized and normalized["status"] not in ALL_STATUSES:
            raise ValueError(f"Unsupported job status: {normalized['status']}")
        if "progress" in normalized:
            normalized["progress"] = _validate_progress(normalized["progress"])
        for field in ("chunks_total", "chunks_done", "chunks_failed"):
            if field in normalized:
                normalized[field] = _validate_count(normalized[field], field)
        if "pid" in normalized and normalized["pid"] is not None:
            normalized["pid"] = int(normalized["pid"])
            if normalized["pid"] <= 0:
                raise ValueError("pid must be positive")
        if "owner_id" in normalized and normalized["owner_id"] is not None:
            normalized["owner_id"] = str(normalized["owner_id"])
            if not normalized["owner_id"]:
                raise ValueError("owner_id must not be empty")
        if "lease_expires_at" in normalized and normalized["lease_expires_at"] is not None:
            normalized["lease_expires_at"] = str(normalized["lease_expires_at"])
        for field in ("cancel_requested", "cached"):
            if field in normalized:
                normalized[field] = int(bool(normalized[field]))
        if "options" in normalized:
            options = dict(normalized.pop("options") or {})
            normalized["options_json"] = _json_dump(options)
            normalized["semantic_key"] = _semantic_key(options)
        if "result" in normalized:
            result = normalized.pop("result")
            normalized["result_json"] = None if result is None else _json_dump(result)

        now = _utc_now()
        requested_status = normalized.get("status")
        if requested_status in {"completed", "completed_with_errors"}:
            normalized.setdefault("progress", 100.0)
        if requested_status in TERMINAL_STATUSES:
            normalized.setdefault("finished_at", now)
            normalized.setdefault("pid", None)
        normalized["updated_at"] = now

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        cancel_clause = "" if allow_when_cancelling else " AND cancel_requested = 0"
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                f"SELECT started_at, status, cancel_requested FROM jobs "
                f"WHERE job_id = ? AND status IN ({placeholders}){cancel_clause}",
                (job_id, *sorted(ACTIVE_STATUSES)),
            ).fetchone()
            if existing is None:
                return None
            if (
                requested_status in {"running", "cancelling"}
                and existing["started_at"] is None
            ):
                normalized.setdefault("started_at", now)

            assignments = ", ".join(f"{name} = ?" for name in normalized)
            values = list(normalized.values())
            values.extend([job_id, *sorted(ACTIVE_STATUSES)])
            cursor = connection.execute(
                f"UPDATE jobs SET {assignments} WHERE job_id = ? "  # noqa: S608
                f"AND status IN ({placeholders}){cancel_clause}",
                values,
            )
            if cursor.rowcount != 1:
                return None
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return self._from_row(row) if row is not None else None

    def cancel_monitor(
        self,
        job_id: str,
        *,
        min_interval_seconds: float = 0.5,
        max_transient_errors: int = 3,
    ) -> JobCancelMonitor:
        """Return a reusable, throttled cancellation monitor for one worker."""

        return JobCancelMonitor(
            self.database_path,
            job_id,
            busy_timeout_ms=self.busy_timeout_ms,
            min_interval_seconds=min_interval_seconds,
            max_transient_errors=max_transient_errors,
        )

    def find_active(
        self,
        cache_key: str,
        mode: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> JobRecord | None:
        """Return the newest matching active job for a cache entry."""

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        parameters: list[Any] = [cache_key, *sorted(ACTIVE_STATUSES)]
        mode_clause = ""
        if mode is not None:
            mode_clause = " AND mode = ?"
            parameters.append(mode)
        semantic_clause = ""
        if options is not None:
            semantic_clause = " AND semantic_key = ?"
            parameters.append(_semantic_key(options))
        with self._connection() as connection:
            row = connection.execute(
                f"""
                SELECT * FROM jobs
                WHERE cache_key = ? AND status IN ({placeholders})
                      {mode_clause}{semantic_clause}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                parameters,
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def list_active(
        self,
        *,
        limit: int | None = None,
        owner_id: str | None = None,
    ) -> list[JobRecord]:
        """Return active jobs, optionally bounded and restricted by owner."""

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        parameters: list[Any] = [*sorted(ACTIVE_STATUSES)]
        owner_clause = ""
        if owner_id is not None:
            owner_clause = " AND owner_id = ?"
            parameters.append(owner_id)
        limit_clause = ""
        if limit is not None:
            if not 1 <= int(limit) <= 10_000:
                raise ValueError("limit must be between 1 and 10000")
            limit_clause = " LIMIT ?"
            parameters.append(int(limit))
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM jobs
                WHERE status IN ({placeholders}){owner_clause}
                ORDER BY created_at ASC
                {limit_clause}
                """,
                parameters,
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def list_queued_for_owner(
        self,
        owner_id: str,
        *,
        limit: int,
    ) -> list[JobRecord]:
        """Return only a bounded claimable queue slice for one manager."""

        bounded = int(limit)
        if not 1 <= bounded <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        now = _utc_now()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued'
                  AND (
                    owner_id = ? OR owner_id IS NULL OR lease_expires_at IS NULL
                    OR lease_expires_at <= ?
                  )
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (owner_id, now, bounded),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def claim_queued(
        self,
        job_id: str,
        owner_id: str,
        *,
        lease_seconds: float,
    ) -> JobRecord | None:
        """Atomically claim one queued row without stealing a live lease."""

        now = _utc_now()
        lease_expires_at = _utc_after(lease_seconds)
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'running', stage = 'starting',
                    progress = CASE WHEN progress < 0.5 THEN 0.5 ELSE progress END,
                    owner_id = ?, lease_expires_at = ?,
                    started_at = COALESCE(started_at, ?), updated_at = ?
                WHERE job_id = ? AND status = 'queued'
                  AND (
                    owner_id = ? OR owner_id IS NULL OR lease_expires_at IS NULL
                    OR lease_expires_at <= ?
                  )
                """,
                (
                    owner_id,
                    lease_expires_at,
                    now,
                    now,
                    job_id,
                    owner_id,
                    now,
                ),
            )
        return self.get(job_id) if cursor.rowcount == 1 else None

    def set_worker_pid(
        self,
        job_id: str,
        owner_id: str,
        pid: int,
        *,
        lease_seconds: float,
    ) -> JobRecord | None:
        """Attach a PID only while the claimed job is still active.

        A fast worker may finish before ``Popen`` returns control to its parent;
        the status predicate prevents this update from resurrecting that terminal
        row as ``running``.
        """

        normalized_pid = int(pid)
        if normalized_pid <= 0:
            raise ValueError("pid must be positive")
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET pid = ?, lease_expires_at = ?, updated_at = ?
                WHERE job_id = ? AND owner_id = ?
                  AND status IN ({placeholders})
                """,
                (
                    normalized_pid,
                    _utc_after(lease_seconds),
                    now,
                    job_id,
                    owner_id,
                    *sorted(ACTIVE_STATUSES),
                ),
            )
        return self.get(job_id) if cursor.rowcount == 1 else None

    def renew_owner_leases(self, owner_id: str, *, lease_seconds: float) -> int:
        """Renew only executing leases belonging to one live manager instance.

        Queued rows keep their initial short ownership lease and may be claimed
        by another instance after it expires; rewriting an unbounded queue on
        every scheduler tick would otherwise create avoidable SQLite churn.
        """

        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET lease_expires_at = ?, updated_at = ?
                WHERE owner_id = ? AND status IN ('running', 'cancelling')
                """,
                (
                    _utc_after(lease_seconds),
                    now,
                    owner_id,
                ),
            )
        return cursor.rowcount

    def list_recoverable_active(self, *, limit: int = 1000) -> list[JobRecord]:
        """Return expired executing rows; queued work is claimed separately."""

        bounded = int(limit)
        if not 1 <= bounded <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        now = _utc_now()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('running', 'cancelling')
                  AND (owner_id IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, bounded),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def adopt_expired_active(
        self,
        job_id: str,
        owner_id: str,
        *,
        lease_seconds: float,
    ) -> JobRecord | None:
        """Adopt a live orphan only after its prior manager lease expired."""

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET owner_id = ?, lease_expires_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ({placeholders})
                  AND (owner_id IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= ?)
                """,
                (
                    owner_id,
                    _utc_after(lease_seconds),
                    now,
                    job_id,
                    *sorted(ACTIVE_STATUSES),
                    now,
                ),
            )
        return self.get(job_id) if cursor.rowcount == 1 else None

    def fail_owned_active(
        self,
        job_id: str,
        owner_id: str,
        *,
        stage: str,
        error: str,
    ) -> JobRecord | None:
        """Fail an active row only when this manager still owns it."""

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET status = 'failed', stage = ?, error = ?, pid = NULL,
                    finished_at = ?, updated_at = ?
                WHERE job_id = ? AND owner_id = ?
                  AND status IN ({placeholders})
                """,
                (
                    stage,
                    error,
                    now,
                    now,
                    job_id,
                    owner_id,
                    *sorted(ACTIVE_STATUSES),
                ),
            )
        return self.get(job_id) if cursor.rowcount == 1 else None

    def reconcile_expired_job(self, job_id: str, *, reason: str) -> bool:
        """Terminalize one orphan only if its manager lease is still expired."""

        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET status = CASE WHEN cancel_requested = 1 THEN 'cancelled' ELSE 'interrupted' END,
                    stage = CASE WHEN cancel_requested = 1 THEN 'cancelled' ELSE 'interrupted' END,
                    error = CASE WHEN cancel_requested = 1 THEN error ELSE COALESCE(error, ?) END,
                    pid = NULL, finished_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ({placeholders})
                  AND (owner_id IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= ?)
                """,
                (
                    reason,
                    now,
                    now,
                    job_id,
                    *sorted(ACTIVE_STATUSES),
                    now,
                ),
            )
        return cursor.rowcount == 1

    def find_latest_completed(
        self,
        cache_key: str,
        mode: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> JobRecord | None:
        """Return the newest fully completed semantic match for a cache entry."""

        parameters: list[Any] = [cache_key]
        mode_clause = ""
        if mode is not None:
            mode_clause = " AND mode = ?"
            parameters.append(mode)
        semantic_clause = ""
        if options is not None:
            semantic_clause = " AND semantic_key = ?"
            parameters.append(_semantic_key(options))
        with self._connection() as connection:
            row = connection.execute(
                f"""
                SELECT * FROM jobs
                WHERE cache_key = ?
                  AND status = 'completed'
                  {mode_clause}{semantic_clause}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                parameters,
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def list_jobs(self, *, limit: int = 100) -> list[JobRecord]:
        """Return recent jobs without exposing an unbounded database response."""

        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def request_cancel(self, job_id: str) -> bool:
        """Persist a cancellation request for an active job.

        Returns false for an unknown or already-terminal job.
        """

        now = _utc_now()
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        parameters: list[Any] = [now, job_id, *sorted(ACTIVE_STATUSES)]
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET cancel_requested = 1,
                    status = 'cancelling',
                    stage = 'cancelling',
                    updated_at = ?
                WHERE job_id = ? AND status IN ({placeholders})
                """,
                parameters,
            )
        return cursor.rowcount == 1

    def is_cancel_requested(self, job_id: str) -> bool:
        """Return whether cancellation was requested for an existing job."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT cancel_requested FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return bool(row["cancel_requested"]) if row is not None else False

    def reconcile(
        self,
        *,
        reason: str = "Server restarted before the background job finished",
    ) -> int:
        """Mark jobs left active by a prior server process as terminal.

        Jobs with a persisted cancel request become ``cancelled``; other active
        jobs become ``interrupted``.  The number of reconciled rows is returned.
        """

        now = _utc_now()
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        parameters: list[Any] = [reason, now, now, *sorted(ACTIVE_STATUSES)]
        with self._connection() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET status = CASE
                        WHEN cancel_requested = 1 THEN 'cancelled'
                        ELSE 'interrupted'
                    END,
                    stage = CASE
                        WHEN cancel_requested = 1 THEN 'cancelled'
                        ELSE 'interrupted'
                    END,
                    error = CASE
                        WHEN cancel_requested = 1 THEN error
                        ELSE COALESCE(error, ?)
                    END,
                    pid = NULL,
                    finished_at = ?,
                    updated_at = ?
                WHERE status IN ({placeholders})
                """,
                parameters,
            )
        return cursor.rowcount

    # Explicit aliases make call sites self-documenting without retaining state.
    create_job = create
    get_job = get
    update_job = update
    reconcile_active = reconcile


class JobCancelMonitor:
    """Throttled, single-connection reader for a worker's cancel flag.

    Avoids opening a new SQLite connection at 10 Hz during long FFmpeg runs and
    distinguishes transient lock contention from permanent database failure.
    """

    def __init__(
        self,
        database_path: Path,
        job_id: str,
        *,
        busy_timeout_ms: int = 5000,
        min_interval_seconds: float = 0.5,
        max_transient_errors: int = 3,
    ) -> None:
        self.database_path = Path(database_path)
        self.job_id = str(job_id)
        self.busy_timeout_ms = max(1, int(busy_timeout_ms))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.max_transient_errors = max(1, int(max_transient_errors))
        self._conn: sqlite3.Connection | None = None
        self._last_checked: float = -1.0
        self._cached_cancelled: bool = False
        self._consecutive_errors: int = 0

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"{self.database_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(
                uri,
                uri=True,
                timeout=self.busy_timeout_ms / 1000.0,
                check_same_thread=False,
            )
            conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            self._conn = conn
        return self._conn

    def _query_flag(self) -> bool:
        conn = self._ensure_connection()
        row = conn.execute(
            "SELECT cancel_requested, status FROM jobs WHERE job_id = ?",
            (self.job_id,),
        ).fetchone()
        if row is None:
            return False
        return bool(row[0]) or str(row[1]) in TERMINAL_STATUSES

    def __call__(self, *, force: bool = False) -> bool:
        if self._cached_cancelled:
            return True
        now = time.monotonic()
        if (
            not force
            and self._last_checked >= 0.0
            and (now - self._last_checked) < self.min_interval_seconds
        ):
            return self._cached_cancelled
        try:
            cancelled = self._query_flag()
            self._consecutive_errors = 0
            self._last_checked = now
            self._cached_cancelled = cancelled
            return cancelled
        except sqlite3.OperationalError as error:
            self._consecutive_errors += 1
            self._last_checked = now
            if self._consecutive_errors > self.max_transient_errors:
                raise RuntimeError(
                    f"Persistent SQLite error while checking cancel flag: {error}"
                ) from error
            return self._cached_cancelled
        except sqlite3.Error as error:
            raise RuntimeError(
                f"SQLite error while checking cancel flag: {error}"
            ) from error

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def __enter__(self) -> JobCancelMonitor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

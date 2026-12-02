"""Source fingerprinting and project-local persistent cache layout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .security import validate_source_path

if TYPE_CHECKING:
    from .config import Settings


_CACHE_KEY_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def replace_file(
    source: str | Path,
    target: str | Path,
    *,
    attempts: int = 8,
    initial_delay_seconds: float = 0.02,
) -> None:
    """Atomically replace a cache file with bounded Windows sharing retries."""

    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    source_path = Path(source)
    target_path = Path(target)
    for attempt in range(attempts):
        try:
            os.replace(source_path, target_path)
            return
        except OSError as error:
            transient_windows_error = getattr(error, "winerror", None) in {5, 32, 33}
            if not transient_windows_error or attempt + 1 >= attempts:
                raise
            time.sleep(min(0.25, initial_delay_seconds * (2**attempt)))


def _canonical_path(path: Path) -> str:
    text = str(path)
    return text.casefold() if os.name == "nt" else text


@dataclass(frozen=True, slots=True)
class SourceFingerprint:
    """Stable identity for one exact version of a local source file."""

    path: Path
    size: int
    mtime_ns: int
    cache_key: str

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        allowed_roots: Sequence[Path] = (),
        require_allowed_roots: bool = False,
    ) -> SourceFingerprint:
        """Resolve and stat a source without opening or modifying its contents."""

        source = validate_source_path(
            path,
            allowed_roots=allowed_roots,
            require_allowed_roots=require_allowed_roots,
            must_be_file=True,
        )
        stat = source.stat()
        canonical = {
            "path": _canonical_path(source),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        encoded = json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return cls(
            path=source,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            cache_key=hashlib.sha256(encoded).hexdigest(),
        )

    def to_dict(self) -> dict[str, str | int]:
        """Return a JSON-safe representation."""

        return {
            "path": str(self.path),
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "cache_key": self.cache_key,
        }

    def still_matches_source(self) -> bool:
        """Return false when the source was replaced or modified after indexing."""

        try:
            current = SourceFingerprint.from_path(self.path)
        except (FileNotFoundError, OSError, ValueError):
            return False
        return current.cache_key == self.cache_key


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON by replacing from the same directory."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep the same-directory temporary basename short.  Repeating the target
    # name plus a full UUID can cross the legacy Windows MAX_PATH boundary even
    # when the final artifact path itself is valid.
    temporary = target.parent / f".tmp-{uuid.uuid4().hex[:16]}"
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: str | Path, default: Any = None) -> Any:
    """Read UTF-8 JSON, returning ``default`` only when the file is absent."""

    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return default


@dataclass(frozen=True, slots=True)
class CacheEntryPaths:
    """All persistent artifacts belonging to one source fingerprint."""

    root: Path
    metadata_path: Path
    fingerprint_path: Path
    scene_index_path: Path
    audio_activity_path: Path
    transcript_dir: Path
    transcript_manifest_path: Path
    transcript_chunks_dir: Path
    thumbnails_dir: Path
    contact_sheets_dir: Path
    temp_dir: Path

    def ensure(self) -> CacheEntryPaths:
        """Create the directories for this cache entry and return itself."""

        for directory in (
            self.root,
            self.transcript_dir,
            self.transcript_chunks_dir,
            self.thumbnails_dir,
            self.contact_sheets_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self


class CacheLayout:
    """Validated directory topology rooted inside the current project."""

    def __init__(
        self,
        root: str | Path,
        project_root: str | Path | None = None,
        *,
        allowed_source_roots: Sequence[Path] = (),
        require_allowed_roots: bool = False,
    ) -> None:
        project = (
            Path(project_root).resolve(strict=False)
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )
        candidate = Path(root)
        if not candidate.is_absolute():
            candidate = project / candidate
        candidate = candidate.resolve(strict=False)
        if not candidate.is_relative_to(project):
            raise ValueError("Cache root must remain inside the project directory")

        self.project_root = project
        self.root = candidate
        self.allowed_source_roots: tuple[Path, ...] = tuple(allowed_source_roots)
        self.require_allowed_roots: bool = bool(require_allowed_roots)
        self.entries_dir = self.root / "entries"
        self.jobs_dir = self.root / "jobs"
        self.models_dir = self.root / "models"
        self.logs_dir = self.root / "logs"
        self.temp_dir = self.root / "temp"
        self.database_path = self.root / "jobs.sqlite3"
        self.whisper_models_dir = self.models_dir / "openai-whisper"

        for directory in (
            self.root,
            self.entries_dir,
            self.jobs_dir,
            self.models_dir,
            self.logs_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(cls, settings: Settings) -> CacheLayout:
        """Construct the layout from validated settings."""

        return cls(
            settings.cache_dir,
            settings.project_root,
            allowed_source_roots=settings.allowed_source_roots,
            require_allowed_roots=settings.require_allowed_roots,
        )

    def ensure_safe_path(self, path: str | Path) -> Path:
        """Publicly verify that a cache write target does not escape the cache."""

        return self._safe_path(path)

    def _safe_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        candidate = candidate.resolve(strict=False)
        if not candidate.is_relative_to(self.root):
            raise ValueError("Artifact path must remain inside the analysis cache")
        return candidate

    @staticmethod
    def _validate_cache_key(cache_key: str) -> str:
        normalized = cache_key.casefold()
        if not _CACHE_KEY_PATTERN.fullmatch(normalized):
            raise ValueError("cache_key must be a 64-character hexadecimal SHA-256")
        return normalized

    @staticmethod
    def _validate_safe_name(value: str, label: str) -> str:
        if not _SAFE_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"{label} contains unsupported characters")
        return value

    def entry(self, cache_key: str, *, create: bool = True) -> CacheEntryPaths:
        """Return all paths for ``cache_key``, optionally creating directories."""

        key = self._validate_cache_key(cache_key)
        root = self.entries_dir / key
        transcript_dir = root / "transcript"
        paths = CacheEntryPaths(
            root=root,
            metadata_path=root / "metadata.json",
            fingerprint_path=root / "source.json",
            scene_index_path=root / "scene-index.json",
            audio_activity_path=root / "audio-activity.json",
            transcript_dir=transcript_dir,
            transcript_manifest_path=transcript_dir / "manifest.json",
            transcript_chunks_dir=transcript_dir / "chunks",
            thumbnails_dir=root / "thumbnails",
            contact_sheets_dir=root / "contact-sheets",
            temp_dir=root / "temp",
        )
        return paths.ensure() if create else paths

    def for_source(
        self,
        source: str | Path,
        *,
        create: bool = True,
        allow_cache_artifact: bool = False,
    ) -> tuple[SourceFingerprint, CacheEntryPaths]:
        """Fingerprint a source and return its versioned cache entry."""

        roots = (
            (*self.allowed_source_roots, self.root)
            if allow_cache_artifact and self.allowed_source_roots
            else self.allowed_source_roots
        )
        require = self.require_allowed_roots and not allow_cache_artifact
        if allow_cache_artifact and self.require_allowed_roots and not roots:
            roots = (self.root,)
            require = True
        fingerprint = SourceFingerprint.from_path(
            source,
            allowed_roots=roots,
            require_allowed_roots=require,
        )
        return fingerprint, self.entry(fingerprint.cache_key, create=create)

    def model_dir(self, backend: str, *, create: bool = True) -> Path:
        """Return a backend-specific, project-local model cache directory."""

        safe_backend = self._validate_safe_name(backend, "backend")
        directory = self.models_dir / safe_backend
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        return directory

    def job_log_path(self, job_id: str) -> Path:
        """Return the stderr/file-log destination for one worker."""

        safe_job_id = self._validate_safe_name(job_id, "job_id")
        directory = self.jobs_dir / safe_job_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "worker.log"

    def job_temp_dir(self, job_id: str, *, create: bool = True) -> Path:
        """Return a cache-local temporary directory owned by one job."""

        safe_job_id = self._validate_safe_name(job_id, "job_id")
        directory = self.temp_dir / "jobs" / safe_job_id
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        return directory

    def write_json(self, path: str | Path, payload: Any) -> Path:
        """Validate and atomically write one JSON artifact inside this cache."""

        target = self._safe_path(path)
        atomic_write_json(target, payload)
        return target

    def read_json(self, path: str | Path, default: Any = None) -> Any:
        """Validate and read one JSON artifact inside this cache."""

        return read_json(self._safe_path(path), default)

    def cleanup_orphaned_temp(
        self,
        *,
        active_cache_keys: set[str] | frozenset[str] = frozenset(),
        active_job_ids: set[str] | frozenset[str] = frozenset(),
        min_age_seconds: float = 3600.0,
    ) -> dict[str, int]:
        """Remove stale temp artifacts without ever touching active or user outputs."""

        cutoff = time.time() - max(0.0, float(min_age_seconds))
        removed_files = 0
        removed_dirs = 0
        freed_bytes = 0

        jobs_temp = self.temp_dir / "jobs"
        if jobs_temp.is_dir():
            for child in list(jobs_temp.iterdir()):
                if child.name in active_job_ids:
                    continue
                try:
                    if child.stat().st_mtime > cutoff:
                        continue
                    if child.is_dir():
                        size = sum(
                            f.stat().st_size
                            for f in child.rglob("*")
                            if f.is_file()
                        )
                        shutil.rmtree(child, ignore_errors=True)
                        removed_dirs += 1
                        freed_bytes += size
                    elif child.is_file():
                        size = child.stat().st_size
                        child.unlink(missing_ok=True)
                        removed_files += 1
                        freed_bytes += size
                except OSError:
                    continue

        if self.entries_dir.is_dir():
            for entry_dir in list(self.entries_dir.iterdir()):
                if not entry_dir.is_dir() or entry_dir.name in active_cache_keys:
                    continue
                entry_temp = entry_dir / "temp"
                if not entry_temp.is_dir():
                    continue
                for child in list(entry_temp.iterdir()):
                    try:
                        if child.stat().st_mtime > cutoff:
                            continue
                        if child.is_dir():
                            size = sum(
                                f.stat().st_size
                                for f in child.rglob("*")
                                if f.is_file()
                            )
                            shutil.rmtree(child, ignore_errors=True)
                            removed_dirs += 1
                            freed_bytes += size
                        elif child.is_file():
                            size = child.stat().st_size
                            child.unlink(missing_ok=True)
                            removed_files += 1
                            freed_bytes += size
                    except OSError:
                        continue

        return {
            "removed_files": removed_files,
            "removed_dirs": removed_dirs,
            "freed_bytes": freed_bytes,
        }

    def enforce_disposable_quota(
        self,
        max_cache_size_mb: int,
        *,
        active_cache_keys: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Evict only disposable thumbnails/contact-sheets/temp when over quota.

        Protected artifacts (transcripts, audio QA reports, metadata, scene
        indices, enhanced outputs, models, and jobs.sqlite3) are NEVER deleted.
        """

        limit_bytes = int(max_cache_size_mb) * 1024 * 1024
        if limit_bytes <= 0 or not self.entries_dir.is_dir():
            return {
                "evicted_files": 0,
                "freed_bytes": 0,
                "remaining_bytes": 0,
                "quota_exceeded": False,
                "warning": None,
            }

        total_bytes = 0
        disposable: list[tuple[float, int, Path]] = []
        disposable_folders = {"thumbnails", "contact-sheets", "temp"}

        for entry_dir in self.entries_dir.iterdir():
            if not entry_dir.is_dir():
                continue
            is_active = entry_dir.name in active_cache_keys
            for file_path in entry_dir.rglob("*"):
                if not file_path.is_file():
                    continue
                try:
                    st = file_path.stat()
                except OSError:
                    continue
                total_bytes += st.st_size
                if is_active:
                    continue
                try:
                    rel_parts = file_path.relative_to(entry_dir).parts
                except ValueError:
                    continue
                if rel_parts and rel_parts[0] in disposable_folders:
                    disposable.append((st.st_mtime, st.st_size, file_path))

        evicted_files = 0
        freed_bytes = 0
        if total_bytes > limit_bytes:
            disposable.sort(key=lambda item: item[0])  # Oldest first (LRU)
            for _, size, path in disposable:
                if total_bytes <= limit_bytes:
                    break
                try:
                    path.unlink(missing_ok=True)
                    total_bytes -= size
                    freed_bytes += size
                    evicted_files += 1
                except OSError:
                    continue

        still_over = total_bytes > limit_bytes
        return {
            "evicted_files": evicted_files,
            "freed_bytes": freed_bytes,
            "remaining_bytes": total_bytes,
            "quota_exceeded": still_over,
            "warning": (
                "cache_quota_exceeded_by_protected_artifacts"
                if still_over
                else None
            ),
        }

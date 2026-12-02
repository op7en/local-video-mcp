"""Path, argument, and child-process environment security guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import os
from pathlib import Path
import re
import stat


FFMPEG_DEFAULT_MAX_ALLOC_BYTES = 536_870_912  # 512 MiB
FFMPEG_INPUT_FORMATS = "aac,aiff,avi,flac,matroska,webm,mov,mp3,mpeg,mpegts,ogg,wav"

_LANGUAGE_PATTERN = re.compile(r"^(?:auto|[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?)$")
_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DRIVE_PREFIX_PATTERN = re.compile(r"^[A-Za-z]:")
_WINDOWS_RESERVED_DEVICES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_SAFE_SUBPROCESS_ENV_KEYS = frozenset(
    {
        "COMSPEC",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "NUMBER_OF_PROCESSORS",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "VIRTUAL_ENV",
        "WINDIR",
    }
)


def reject_unsafe_path_syntax(path: str | os.PathLike[str]) -> str:
    """Reject UNC, Windows device, ADS, and reserved device names before OS calls.

    Running this lexical check prior to ``Path.resolve()`` or ``stat()`` ensures
    Windows never initiates outbound SMB/NTLMv2 connections for UNC paths.
    """

    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Path must be a non-empty string")
    if "\x00" in raw:
        raise ValueError("Path must not contain NUL bytes")

    normalized_slashes = raw.replace("/", "\\")
    if normalized_slashes.startswith(("\\\\.\\", "\\\\?\\")):
        raise PermissionError("Windows device and extended namespace paths are not permitted")
    if normalized_slashes.startswith("\\\\"):
        raise PermissionError("UNC and network paths are not permitted")

    remainder = normalized_slashes
    if _DRIVE_PREFIX_PATTERN.match(remainder):
        remainder = remainder[2:]

    if ":" in remainder:
        raise PermissionError("Alternate data streams and embedded colons are not permitted")

    for segment in remainder.split("\\"):
        if not segment or segment in {".", ".."}:
            continue
        stem = segment.rstrip(" .").split(".", 1)[0].casefold()
        if stem in _WINDOWS_RESERVED_DEVICES:
            raise PermissionError(f"Reserved Windows device name is not permitted: {segment}")

    return raw


def inspect_local_component(path: Path) -> os.stat_result:
    """Read a path component's metadata without following a link."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise PermissionError(
            "Links and reparse points are not permitted in VIDEO_MCP_ALLOWED_ROOTS paths"
        )
    return info


def reject_link_components(path: Path) -> None:
    """Inspect each component without following links or Windows reparse points."""
    for component in (*reversed(path.parents), path):
        inspect_local_component(component)


def absolute_local_path(raw: str) -> Path:
    path = Path(os.path.abspath(Path(raw).expanduser()))
    reject_unsafe_path_syntax(path)
    if os.name == "nt":
        from ctypes import windll

        # Reject mapped shares before inspecting any components.
        if windll.kernel32.GetDriveTypeW(str(path.anchor)) not in {2, 3, 5, 6}:
            raise PermissionError("Path must be on a local Windows drive")
    return path


def parse_allowed_roots(raw: str | None) -> tuple[Path, ...]:
    """Parse an os.pathsep-delimited allow-list of local source directories."""

    if not raw or not raw.strip():
        return ()
    roots: list[Path] = []
    seen: set[str] = set()
    for part in raw.split(os.pathsep):
        item = part.strip()
        if not item:
            continue
        resolved = absolute_local_path(reject_unsafe_path_syntax(item))
        reject_link_components(resolved)
        if not resolved.is_dir():
            raise ValueError("VIDEO_MCP_ALLOWED_ROOTS entries must be directories")
        key = str(resolved).casefold() if os.name == "nt" else str(resolved)
        if key not in seen:
            seen.add(key)
            roots.append(resolved)
    return tuple(roots)


def validate_source_path(
    path: str | os.PathLike[str],
    *,
    allowed_roots: Sequence[Path] = (),
    require_allowed_roots: bool = False,
    must_be_file: bool = True,
) -> Path:
    """Validate and resolve a local media file or folder against path boundaries."""

    raw = reject_unsafe_path_syntax(path)
    if require_allowed_roots and not allowed_roots:
        raise PermissionError(
            "VIDEO_MCP_ALLOWED_ROOTS must be configured when "
            "VIDEO_MCP_REQUIRE_ALLOWED_ROOTS is enabled"
        )
    resolved = absolute_local_path(raw)
    if allowed_roots and not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise PermissionError("Source path is outside VIDEO_MCP_ALLOWED_ROOTS")
    reject_link_components(resolved)
    if must_be_file and not resolved.is_file():
        raise ValueError(f"Source is not a file: {resolved}")
    return resolved


def validate_language(language: str) -> str:
    """Validate and normalize a Whisper language parameter."""

    if not isinstance(language, str):
        raise ValueError("language must be a string")
    cleaned = language.strip()
    if not cleaned or len(cleaned) > 16 or not _LANGUAGE_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "language must be 'auto' or a valid ISO language code (e.g. 'en', 'ru')"
        )
    return cleaned.casefold()


def validate_job_id(job_id: str) -> str:
    """Validate a job identifier before database or filesystem lookup."""

    if not isinstance(job_id, str) or not _JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("job_id contains unsupported characters or length")
    return job_id


def sanitize_subprocess_env(
    source_env: Mapping[str, str] | None = None,
    *,
    extra_allow_keys: Iterable[str] = (),
    temp_dir: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Build a minimal child environment that excludes credentials and tokens."""

    env = os.environ if source_env is None else source_env
    allowed_upper = {
        key.upper() for key in _SAFE_SUBPROCESS_ENV_KEYS
    } | {key.upper() for key in extra_allow_keys}
    sanitized: dict[str, str] = {}
    for key, value in env.items():
        if key.upper() in allowed_upper:
            sanitized[key] = str(value)
    if temp_dir is not None:
        temp_text = os.fspath(temp_dir)
        sanitized["TEMP"] = temp_text
        sanitized["TMP"] = temp_text
    return sanitized

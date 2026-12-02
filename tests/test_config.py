from __future__ import annotations

from pathlib import Path

import pytest

from video_mcp.config import Settings


FLOAT_ENV_NAMES = (
    "TRANSCRIPTION_CHUNK_SECONDS",
    "TRANSCRIPTION_OVERLAP_SECONDS",
    "SCENE_THRESHOLD",
    "AUDIO_SILENCE_THRESHOLD_DB",
    "AUDIO_SILENCE_MIN_SECONDS",
    "AUDIO_ACTIVITY_WINDOW_SECONDS",
    "FFPROBE_TIMEOUT_SECONDS",
    "FFMPEG_TIMEOUT_SECONDS",
    "FRAME_TIMEOUT_SECONDS",
    "TRANSCRIPTION_CHUNK_TIMEOUT_SECONDS",
    "JOB_CANCEL_GRACE_SECONDS",
)

INTEGER_ENV_NAMES = (
    "SCENE_SAMPLE_COUNT",
    "MAX_INDEX_WORKERS",
    "THUMBNAIL_WIDTH",
)


@pytest.mark.parametrize("name", FLOAT_ENV_NAMES)
@pytest.mark.parametrize("value", ("nan", "inf", "-inf", "Infinity"))
def test_all_float_settings_reject_nonfinite_values(
    tmp_path: Path,
    name: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be finite$"):
        Settings.from_env(tmp_path, {name: value})


@pytest.mark.parametrize("name", INTEGER_ENV_NAMES)
@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_all_integer_settings_reject_nonfinite_text(
    tmp_path: Path,
    name: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be an integer$"):
        Settings.from_env(tmp_path, {name: value})


def test_prefixed_timeout_alias_rejects_nonfinite_value(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match=r"^FFPROBE_TIMEOUT_SECONDS must be finite$",
    ):
        Settings.from_env(
            tmp_path,
            {"VIDEO_MCP_FFPROBE_TIMEOUT_SECONDS": "nan"},
        )

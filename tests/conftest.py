from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="session")
def ffmpeg_bin() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("ffmpeg is not available on PATH")
    return executable


@pytest.fixture(scope="session")
def synthetic_video(
    tmp_path_factory: pytest.TempPathFactory,
    ffmpeg_bin: str,
) -> Path:
    """Create an eight-second fixture with speech-like tone and silence gaps."""

    output_dir = tmp_path_factory.mktemp("fixtures") / "Юникод путь"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "синтетическое видео.mp4"
    command = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=24:duration=8",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=2",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=16000:duration=2",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=2",
        "-filter_complex",
        "[1:a][2:a][3:a][4:a]concat=n=4:v=0:a=1[a]",
        "-map",
        "0:v:0",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        "-threads",
        "1",
        str(output),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(completed.stderr or "could not create synthetic fixture")
    return output

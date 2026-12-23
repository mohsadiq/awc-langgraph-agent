"""Run docker/entrypoint.sh with stand-ins for the pipeline and the web UI."""

import os
import subprocess
from pathlib import Path

import pytest

ENTRYPOINT = Path(__file__).parents[1] / "docker" / "entrypoint.sh"


@pytest.mark.parametrize(
    ("pipeline_exit", "has_index", "exit_code", "message"),
    [
        (0, True, 0, ""),
        (3, True, 0, "WARNING: the new document index was rejected"),
        (3, False, 3, "there is no previous one"),
        (1, True, 1, "could not update the document index"),
    ],
)
def test_startup(tmp_path, pipeline_exit, has_index, exit_code, message):
    for name, script in {
        "awc-docs-pipeline": f"exit {pipeline_exit}",
        "chainlit": "echo UI started",
    }.items():
        command = tmp_path / name
        command.write_text(f"#!/bin/sh\n{script}\n")
        command.chmod(0o755)
    if has_index:
        (tmp_path / "chroma.sqlite3").touch()

    result = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "CHROMA_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )

    assert result.returncode == exit_code
    assert ("UI started" in result.stdout) == (exit_code == 0)
    assert message in result.stderr

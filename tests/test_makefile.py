"""The Python version transition must not overwrite an existing environment."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("make") is None, reason="GNU Make not installed")
def test_make_venv_leaves_incompatible_existing_environment_intact(tmp_path):
    env = tmp_path / "old_env"
    bin_dir = env / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python3"
    fake_python.write_text("#!/bin/sh\nexit 1\n")
    fake_python.chmod(0o755)
    sentinel = env / "keep_me"
    sentinel.write_text("existing user's environment")
    result = subprocess.run(["make", "venv", f"VENV={env}", "PYTHON_BOOTSTRAP=missing-python"],
                            cwd=ROOT, text=True, capture_output=True, check=False)
    assert result.returncode != 0
    assert "Keep it intact" in result.stdout
    assert sentinel.read_text() == "existing user's environment"
    assert fake_python.read_text() == "#!/bin/sh\nexit 1\n"


@pytest.mark.skipif(shutil.which("make") is None or sys.version_info[:2] != (3, 12),
                    reason="GNU Make and Python 3.12 runtime required")
def test_make_venv_creates_and_reuses_pinned_runtime(tmp_path):
    env = tmp_path / "new_env"
    command = ["make", "venv", f"VENV={env}", f"PYTHON_BOOTSTRAP={sys.executable}"]
    subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
    assert (env / "bin" / "python3").is_file()
    marker = env / "keep_me"
    marker.write_text("not recreated")
    subprocess.run(command[:3] + ["PYTHON_BOOTSTRAP=missing-python"], cwd=ROOT, text=True,
                   capture_output=True, check=True)
    assert marker.read_text() == "not recreated"

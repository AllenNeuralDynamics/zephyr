import os
import subprocess
import sys
import tomllib
from importlib.metadata import distribution
from pathlib import Path

from zephyr import distribution as zephyr_distribution

ROOT = Path(__file__).resolve().parents[1]


def test_the_distribution_is_zephyr_breathing_and_the_import_stays_zephyr():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["name"] == zephyr_distribution.NAME == "zephyr-breathing"
    assert project["project"]["scripts"] == {"zephyr": "zephyr.cli:run"}
    installed = distribution(zephyr_distribution.NAME)
    assert installed.metadata["Name"] == "zephyr-breathing"


def test_the_version_is_the_installed_distribution_s():
    assert zephyr_distribution.version() == distribution("zephyr-breathing").version
    assert zephyr_distribution.version() != "unknown"


def test_the_app_s_session_shows_that_version():
    from zephyr.app import server

    assert server.zephyr_version() == zephyr_distribution.version()


def test_zephyr_version_prints_the_distribution_and_its_version():
    result = subprocess.run(
        [sys.executable, "-c", "from zephyr.cli import run; run()", "--version"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"zephyr-breathing {zephyr_distribution.version()}"


def test_an_environment_variable_named_version_runs_no_command_as_version(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", "from zephyr.cli import run; run()", "schema", "out"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "VERSION": "true"},
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out" / "experiment.schema.json").exists()

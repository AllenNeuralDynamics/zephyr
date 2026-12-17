"""The ``client`` fixture for the browser app's tests: a ``TestClient`` on a temporary
project, its session token set; ``client.zephyr`` is the server's ``AppState``.

A test module uses it with ``pytest_plugins = ["_app"]``; it skips without the ``app``
extra."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from zephyr.app.project import Project
from zephyr.app.server import create_app
from zephyr.app.state import AppState

TOKEN = "test-token"


def make_client(tmp_path, project: Project | None, static_dir=None) -> TestClient:
    state = AppState(project=project, token=TOKEN, recent_file=tmp_path / "app.json")
    app = create_app(state, static_dir=static_dir or tmp_path / "static")
    client = TestClient(app)
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.zephyr = state
    return client


@pytest.fixture
def client(tmp_path):
    """A client of a server on the new project ``<tmp_path>/project``."""
    project = Project.open(tmp_path / "project", create=True)
    with make_client(tmp_path, project) as c:
        yield c

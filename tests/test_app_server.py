"""The browser app's server: the token, the folder listing, opening a project, the
jobs routes and the built front end."""

import json
import sys
import time
from datetime import datetime

import pytest

pytest_plugins = ["_app"]

from _app import TOKEN, make_client
from _clipfiles import touch_clip, write_list

from zephyr.app import main as app_main
from zephyr.app import need_app
from zephyr.app.project import Project
from zephyr.app.state import (
    PREDICTION_SUFFIX,
    VIDEO_LIST,
    AppState,
    config_path,
)


def test_every_api_route_needs_the_token(client):
    bare = {"Authorization": ""}
    routes = [
        ("get", "/api/session"),
        ("get", "/api/files"),
        ("post", "/api/project/open"),
        ("get", "/api/jobs"),
        ("get", "/api/jobs/x/log"),
        ("get", "/api/jobs/x/events"),
        ("post", "/api/jobs/x/cancel"),
        ("get", "/api/measure/sets/x/frames/abc.png"),
        ("get", "/api/no-such-route"),
    ]
    for method, url in routes:
        assert getattr(client, method)(url, headers=bare).status_code == 401, url
        wrong = {"Authorization": "Bearer nope"}
        assert getattr(client, method)(url, headers=wrong).status_code == 401, url
        assert (
            getattr(client, method)(f"{url}?token=nope", headers=bare).status_code
            == 401
        )


def test_the_token_is_taken_from_the_header_or_the_query(client):
    assert client.get("/api/session").status_code == 200
    bare = {"Authorization": ""}
    response = client.get(f"/api/session?token={TOKEN}", headers=bare)
    assert response.status_code == 200
    session = response.json()
    assert set(session) == {
        "version",
        "host",
        "cuda",
        "device",
        "ffmpeg",
        "project",
        "recent",
    }
    assert isinstance(session["cuda"], bool)
    assert session["project"]["name"] == "project"


def test_session_describes_the_project(client, tmp_path):
    project = client.zephyr.project
    run = project.runs_dir / "exp" / "exp" / "seed-1"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"")
    folder = project.predictions_dir / "mice"
    videos = [touch_clip(tmp_path / "videos", g, 1) for g in (1, 2)]
    write_list(folder / VIDEO_LIST, videos)
    text = (folder / VIDEO_LIST).read_text()
    head, second = text.rsplit("box = [10, 10, 32, 32]", 1)
    (folder / VIDEO_LIST).write_text(head + second)  # the second video unplaced
    (folder / f"{videos[0].stem}{PREDICTION_SUFFIX}").write_bytes(b"")
    info = client.get("/api/session").json()["project"]
    assert info["root"] == project.root.as_posix()
    assert info["checkpoints"] == [
        {"path": (run / "best.pt").resolve().as_posix(), "label": "exp · seed 1"}
    ]
    listed = {"name": "mice", "videos": 2, "placed": 1, "predicted": 1}
    assert info["sets"] == [listed | {"checkpoint": None}]  # the list does not say


def test_prediction_suffix_matches_predict():
    from zephyr.predict import SUFFIX

    assert PREDICTION_SUFFIX == SUFFIX


@pytest.mark.parametrize("path", ["../x", "relative/folder", "/a/../b"])
def test_files_refuses_relative_paths_and_dotdot(client, path):
    response = client.get("/api/files", params={"path": path})
    assert response.status_code == 400
    assert response.json()["detail"]


def test_files_lists_dirs_first_and_marks_videos_and_checkpoints(client, tmp_path):
    folder = tmp_path / "listing"
    (folder / "zeta").mkdir(parents=True)
    (folder / "alpha10").mkdir()
    (folder / "alpha9").mkdir()
    (folder / ".hidden").mkdir()
    (folder / "a.mp4").write_bytes(b"12345")
    (folder / "b.pt").write_bytes(b"")
    (folder / "c.txt").write_bytes(b"")
    (folder / "D.MOV").write_bytes(b"")
    listing = client.get("/api/files", params={"path": folder.as_posix()}).json()
    assert listing["path"] == folder.resolve().as_posix()
    assert listing["parent"] == folder.resolve().parent.as_posix()
    names = [e["name"] for e in listing["entries"]]
    assert names == ["alpha9", "alpha10", "zeta", "a.mp4", "b.pt", "c.txt", "D.MOV"]
    kinds = {e["name"]: e["kind"] for e in listing["entries"]}
    assert kinds["zeta"] == "dir"
    assert kinds["a.mp4"] == "video"
    assert kinds["D.MOV"] == "video"
    assert kinds["b.pt"] == "checkpoint"
    assert kinds["c.txt"] == "file"
    entry = listing["entries"][3]
    assert entry["size"] == 5
    assert entry["path"] == (folder / "a.mp4").resolve().as_posix()
    assert listing["entries"][0]["size"] is None


def test_files_without_a_path_lists_home_and_a_missing_folder_is_404(client, tmp_path):
    listing = client.get("/api/files").json()
    from pathlib import Path

    assert listing["path"] == Path.home().resolve().as_posix()
    missing = (tmp_path / "nope").as_posix()
    assert client.get("/api/files", params={"path": missing}).status_code == 404


def test_files_names_the_roots_so_every_drive_can_be_reached(client, tmp_path):
    from pathlib import Path

    listing = client.get("/api/files", params={"path": tmp_path.as_posix()}).json()
    anchor = Path(tmp_path.resolve().anchor).as_posix()
    assert anchor in listing["roots"]
    top = client.get("/api/files", params={"path": anchor}).json()
    assert top["parent"] is None and top["roots"] == listing["roots"]


def test_opening_a_folder_that_is_not_a_project_asks_first(client, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    response = client.post("/api/project/open", json={"path": empty.as_posix()})
    assert response.status_code == 409
    assert response.json()["reason"] == "not_a_project"
    assert not (empty / "experiments").exists()
    response = client.post(
        "/api/project/open", json={"path": empty.as_posix(), "create": True}
    )
    assert response.status_code == 200
    assert response.json()["root"] == empty.resolve().as_posix()
    assert response.json()["name"] == "empty"
    assert (empty / "experiments").is_dir()
    session = client.get("/api/session").json()
    assert session["project"]["root"] == empty.resolve().as_posix()
    recent = session["recent"][0]
    assert recent | {"opened": None} == {
        "path": empty.resolve().as_posix(),
        "name": "empty",
        "opened": None,
    }
    assert datetime.fromisoformat(recent["opened"]).tzinfo is not None
    assert client.post("/api/project/open", json={"path": "../x"}).status_code == 400


def test_recent_projects_are_at_most_five_newest_first_with_when_opened(tmp_path):
    recent = tmp_path / "config" / "app.json"
    old = tmp_path / "old"
    old.mkdir()
    recent.parent.mkdir(parents=True)
    recent.write_text(  # saved before `opened` was recorded
        json.dumps({"recent": [{"path": old.as_posix(), "name": "old"}]})
    )
    state = AppState(project=None, token="t", recent_file=recent)
    assert state.recent() == [{"path": old.as_posix(), "name": "old", "opened": None}]
    for k in range(7):
        state.open_project(tmp_path / f"p{k}", create=True)
    shown = state.recent()
    assert [r["name"] for r in shown] == ["p6", "p5", "p4", "p3", "p2"]
    opened = [datetime.fromisoformat(r["opened"]) for r in shown]
    assert opened == sorted(opened, reverse=True)


def test_recent_projects_persist_in_the_config_file_not_the_project(tmp_path):
    recent = tmp_path / "config" / "app.json"
    state = AppState(project=None, token="t", recent_file=recent)
    one, two = tmp_path / "one", tmp_path / "two"
    state.open_project(one, create=True)
    state.open_project(two, create=True)
    state.open_project(one)
    again = AppState(project=None, token="t", recent_file=recent)
    assert [r["name"] for r in again.recent()] == ["one", "two"]
    assert (
        json.loads(recent.read_text())["recent"][0]["path"] == one.resolve().as_posix()
    )
    assert not list(one.glob("*.json"))


def test_the_config_file_is_in_the_users_config_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    if sys.platform == "win32":
        assert config_path() == tmp_path / "roaming" / "zephyr" / "app.json"
    else:
        assert config_path() == tmp_path / "xdg" / "zephyr" / "app.json"


def test_without_a_built_front_end_pages_say_how_to_build_it(client):
    response = client.get("/", headers={"Authorization": ""})
    assert response.status_code == 200
    assert "front end not built" in response.text
    assert "npm run build" in response.text
    assert "front end not built" in client.get("/measure/anything").text


def test_a_built_front_end_is_served_with_its_index_for_any_page(tmp_path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>zephyr app</html>")
    (static / "assets" / "app.js").write_text("console.log(1)")
    project = Project.open(tmp_path / "p", create=True)
    with make_client(tmp_path, project, static_dir=static) as client:
        bare = {"Authorization": ""}
        assert client.get("/", headers=bare).text == "<html>zephyr app</html>"
        assert client.get("/measure/x", headers=bare).text == "<html>zephyr app</html>"
        assert client.get("/assets/app.js", headers=bare).text == "console.log(1)"
        (tmp_path / "secret.txt").write_text("secret")
        outside = client.get("/assets/%2e%2e/%2e%2e/secret.txt", headers=bare)
        assert "secret" not in outside.text


def test_the_route_list_is_not_served_without_the_token(client):
    bare = {"Authorization": ""}
    for path in ("/openapi.json", "/docs", "/redoc"):
        response = client.get(path, headers=bare)
        assert "/api/measure" not in response.text, path
        assert "openapi" not in response.text.lower(), path


def test_jobs_routes_list_log_stream_and_cancel(client):
    from test_app_jobs import Script

    root = client.zephyr.project.root
    manager = client.zephyr.jobs
    record = manager.submit(
        [Script("print('one'); print('  p: 4/10 frames  40% | x')", root)], "Two lines"
    )
    manager.wait(record.id, 30)
    jobs = client.get("/api/jobs").json()
    assert jobs[0]["id"] == record.id
    assert jobs[0]["state"] == "done"
    assert jobs[0]["label"] == "Two lines"
    assert jobs[0]["progress"] == 0.4
    assert set(jobs[0]) == {
        "id",
        "command",
        "command_line",
        "label",
        "state",
        "progress",
        "returncode",
    }
    log = client.get(f"/api/jobs/{record.id}/log").json()
    assert log["lines"][0] == "one"
    assert log["next"] == 2
    assert client.get(f"/api/jobs/{record.id}/log?start=1").json()["lines"] == [
        "  p: 4/10 frames  40% | x"
    ]
    with client.stream("GET", f"/api/jobs/{record.id}/events") as stream:
        text = "".join(stream.iter_text())
    assert "event: log" in text
    assert '"line": "one"' in text
    assert text.rstrip().endswith("}")
    last = text.strip().split("\n\n")[-1]
    assert last.startswith("event: state")
    assert json.loads(last.split("data: ", 1)[1])["state"] == "done"
    assert client.get("/api/jobs/nope/log").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404

    slow = manager.submit(
        [Script("import time; print('started', flush=True); time.sleep(60)", root)],
        "Slow",
    )
    deadline = time.monotonic() + 30
    while manager.get(slow.id).state != "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    response = client.post(f"/api/jobs/{slow.id}/cancel")
    assert response.status_code == 200
    assert response.json()["state"] == "cancelled"


def test_need_app_names_the_extra(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "fastapi" else real(name, *a),
    )
    with pytest.raises(SystemExit, match=r"zephyr-breathing\[app,gpu\]"):
        need_app()


def test_the_cli_takes_a_project_host_port_and_no_browser(
    monkeypatch, tmp_path, capsys
):
    import zephyr.app as app_module

    ran = {}

    def fake_serve(app, sockets):
        ran.update(
            host=sockets[0].getsockname()[0],
            port=sockets[0].getsockname()[1],
            state=app.state.zephyr,
        )
        for s in sockets:
            s.close()

    monkeypatch.setattr(app_module, "_serve", fake_serve)
    monkeypatch.setattr(app_module, "config_path", lambda: tmp_path / "app.json")
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    folder = tmp_path / "new-project"
    app_main([str(folder), "--port", "8765", "--no-browser"])
    assert ran["host"] == "127.0.0.1"
    assert ran["port"] >= 8765
    assert (folder / "experiments").is_dir()
    assert ran["state"].project.root == folder.resolve()
    out = capsys.readouterr().out
    assert f"http://127.0.0.1:{ran['port']}/?token={ran['state'].token}" in out
    assert opened == []


def test_a_busy_port_moves_to_the_next_and_says_so(monkeypatch, tmp_path, capsys):
    import socket

    import zephyr.app as app_module

    ran = {}

    def fake_serve(app, sockets):
        ran.update(port=sockets[0].getsockname()[1])
        for s in sockets:
            s.close()

    monkeypatch.setattr(app_module, "_serve", fake_serve)
    monkeypatch.setattr(app_module, "config_path", lambda: tmp_path / "app.json")
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        app_main(["--port", str(port), "--no-browser"])
    assert ran["port"] != port
    assert f"port {port} is taken" in capsys.readouterr().out


def test_the_default_host_also_listens_on_ipv6_loopback():
    import socket

    from zephyr.app import listening

    sockets, _port = listening("127.0.0.1", 18765)
    try:
        addresses = {s.getsockname()[0] for s in sockets}
        assert "127.0.0.1" in addresses
        probe = socket.socket(socket.AF_INET6)
        try:
            probe.bind(("::1", 0))
        except OSError:
            return  # no IPv6 loopback on this machine
        finally:
            probe.close()
        assert "::1" in addresses
    finally:
        for s in sockets:
            s.close()


def ipv6_loopback() -> bool:
    import socket

    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


@pytest.mark.skipif(not ipv6_loopback(), reason="no IPv6 loopback on this machine")
def test_a_port_taken_on_ipv6_loopback_only_is_skipped(capsys):
    """``ssh -L 8000:localhost:8000`` may reach ``::1``: another program there would
    get the token link."""
    import socket

    from zephyr.app import listening

    with socket.socket(socket.AF_INET6) as taken:
        taken.bind(("::1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        sockets, chosen = listening("127.0.0.1", port)
        try:
            assert chosen != port
            assert f"port {port} is taken" in capsys.readouterr().out
            assert {s.getsockname()[:2] for s in sockets} == {
                ("127.0.0.1", chosen),
                ("::1", chosen),
            }
        finally:
            for s in sockets:
                s.close()


def test_serving_stops_every_job_however_it_ends(monkeypatch, tmp_path):
    """A second Ctrl+C skips the lifespan's shutdown; the jobs still stop, and an
    open event stream holds the exit for 2 s at most."""
    import uvicorn

    import zephyr.app as app_module
    from zephyr.app.server import create_app

    state = AppState(project=None, token="t", recent_file=tmp_path / "app.json")
    closed, configs = [], []
    monkeypatch.setattr(state.jobs, "close", lambda: closed.append(True))

    def forced_exit(self, sockets=None):
        configs.append(self.config)
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn.Server, "run", forced_exit)
    with pytest.raises(KeyboardInterrupt):
        app_module._serve(create_app(state), [])
    assert closed
    assert configs[0].timeout_graceful_shutdown == 2

"""The browser app's activity log: a ring of what the app did, the command lines it ran
and their output, served as a list and as an event stream."""

import asyncio
import json
import socket
import threading
import time
from datetime import datetime

import pytest

pytest_plugins = ["_app"]

from test_app_jobs import Script

from zephyr.app.jobs import JobManager
from zephyr.app.log import ActivityLog, level_of
from zephyr.app.state import AppState


def test_entries_are_numbered_kept_in_a_ring_and_read_after_a_seq():
    log = ActivityLog(keep=3)
    for k in range(5):
        log.add("app", f"entry {k}")
    entries, next_ = log.since(0)
    assert [e["text"] for e in entries] == ["entry 2", "entry 3", "entry 4"]
    assert [e["seq"] for e in entries] == [3, 4, 5] and next_ == 5
    first = entries[0]
    assert set(first) == {"seq", "time", "source", "level", "text", "job"}
    assert (first["source"], first["level"], first["job"]) == ("app", "info", None)
    assert datetime.fromisoformat(first["time"]).tzinfo is not None
    assert log.since(4) == ([entries[2]], 5)
    assert log.since(5) == ([], 5)
    # a seq beyond the newest is a restarted server's: everything kept
    assert log.since(99) == (entries, 5)
    with pytest.raises(ValueError):
        log.add("nope", "x")


def test_a_line_that_says_warning_or_error_is_logged_so():
    assert level_of("loaded 40 clips") == "info"
    assert level_of("UserWarning: frames dropped") == "warning"
    assert level_of("warning: 3 windows skipped") == "warning"
    assert level_of("Traceback (most recent call last):") == "error"
    assert level_of("ValueError: no frames") == "error"
    assert level_of("error: the list is empty") == "error"
    assert level_of("0 errors found") == "info"


def test_jobs_log_when_queued_started_their_command_lines_output_and_end(tmp_path):
    log = ActivityLog()
    jobs = JobManager(interval=0.05, log=log)
    try:
        ok = jobs.submit(
            [Script("print('hello'); print('warning: careful')", tmp_path)], "Fine"
        )
        jobs.wait(ok.id, 30)
        bad = jobs.submit([Script("raise SystemExit(3)", tmp_path)], "Breaks")
        jobs.wait(bad.id, 30)
        said = jobs.submit(
            [
                Script(
                    "print('cannot read x.pt'); print(''); raise SystemExit(1)",
                    tmp_path,
                )
            ],
            "Says why",
        )
        jobs.wait(said.id, 30)
    finally:
        jobs.close()
    entries, _ = log.since(0)
    mine = [(e["source"], e["level"], e["text"]) for e in entries if e["job"] == ok.id]
    assert mine[0] == ("app", "info", "Queued: Fine")
    assert mine[1] == ("app", "info", "Started: Fine")
    assert mine[2] == ("command", "info", ok.jobs[0].command_line())
    assert ("output", "info", "hello") in mine
    assert ("output", "warning", "warning: careful") in mine
    source, level, text = mine[-1]
    assert (source, level) == ("app", "info") and text.startswith("Finished: Fine in ")
    failed = [e for e in entries if e["job"] == bad.id][-1]
    assert (failed["level"], failed["text"]) == ("error", "Failed: Breaks (exit 3)")
    # a failure says why in red: the command's last words
    failed = [e for e in entries if e["job"] == said.id][-1]
    assert failed["level"] == "error"
    assert failed["text"] == "Failed: Says why (exit 1): cannot read x.pt"
    # the job's own log is not copied anywhere else: the record keeps it
    assert ok.lines == ["hello", "warning: careful"]


def test_the_log_routes_list_and_stream_entries(client):
    log = client.zephyr.log
    log.add("app", "one")
    body = client.get("/api/log").json()
    assert [e["text"] for e in body["entries"]][-1] == "one"
    after = body["next"]
    log.add("app", "two", level="warning")
    later = client.get(f"/api/log?after={after}").json()
    assert [e["text"] for e in later["entries"]] == ["two"]
    assert later["next"] == after + 1
    assert client.get("/api/log?after=x").status_code == 400
    for url in ("/api/log", "/api/log/events"):
        assert client.get(url, headers={"Authorization": ""}).status_code == 401

    log.close()  # the stream replays what is after `after`, then ends with the log
    with client.stream("GET", "/api/log/events?after=0") as stream:
        text = "".join(stream.iter_text())
    events = [e for e in text.strip().split("\n\n") if e.startswith("id:")]
    assert all("event: entry" in e for e in events)
    data = [json.loads(e.split("data: ", 1)[1]) for e in events]
    assert [d["text"] for d in data][-2:] == ["one", "two"]
    assert events[-1].startswith(f"id: {data[-1]['seq']}\n")


def test_live_entries_reach_a_subscriber_and_close_ends_it():
    log = ActivityLog()
    log.add("app", "before")

    async def collect():
        queue, backlog = log.subscribe(after=None)
        assert backlog == []
        threading.Timer(0.05, log.add, ["app", "live"]).start()
        first = await asyncio.wait_for(queue.get(), 5)
        threading.Timer(0.05, log.close).start()
        end = await asyncio.wait_for(queue.get(), 5)
        log.unsubscribe(queue)
        return first, end

    first, end = asyncio.run(collect())
    assert first["text"] == "live" and end is None


def test_project_and_server_errors_are_logged(client, tmp_path, monkeypatch):
    other = tmp_path / "other"
    client.post("/api/project/open", json={"path": other.as_posix(), "create": True})
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert f"Made a project in {other.resolve().as_posix()}" in texts
    client.post("/api/project/open", json={"path": other.as_posix()})
    assert f"Opened the project {other.resolve().as_posix()}" in [
        e["text"] for e in client.zephyr.log.since(0)[0]
    ]

    def boom(state):
        raise RuntimeError("kaput")

    monkeypatch.setattr("zephyr.app.server.session", boom)
    response = client.get("/api/session")
    assert response.status_code == 500
    assert "kaput" in response.json()["detail"]
    last = client.zephyr.log.since(0)[0][-1]
    assert last["level"] == "error" and "GET /api/session" in last["text"]
    assert "kaput" in last["text"]


def test_an_open_log_stream_does_not_hold_the_shutdown(tmp_path):
    """uvicorn waits for open responses (2 s) before it stops; the log's stream ends
    as the server starts stopping, so nothing waits."""
    import httpx

    from zephyr.app import make_server
    from zephyr.app.server import create_app

    state = AppState(project=None, token="t", recent_file=tmp_path / "app.json")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = make_server(create_app(state, static_dir=tmp_path / "static"))
    serving = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    serving.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < deadline and serving.is_alive()
        time.sleep(0.02)
    seen: list = []

    def read():
        url = f"http://127.0.0.1:{port}/api/log/events?token=t"
        with httpx.stream("GET", url, timeout=20) as response:
            seen.append(response.status_code)
            for _chunk in response.iter_text():
                pass
        seen.append("ended")

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while not state.log.subscribers:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    started = time.monotonic()
    server.should_exit = True
    serving.join(10)
    assert not serving.is_alive()
    assert time.monotonic() - started < 1.5  # under the 2 s uvicorn would wait
    reader.join(5)
    assert seen == [200, "ended"]

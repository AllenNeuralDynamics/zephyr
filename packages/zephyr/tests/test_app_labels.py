"""The browser app's label editor on the server: a list's sensor traces, events and
distributions, the detector per video and for all, marks, spans, suggestions, and Save
into the list exactly as ``TuneState.save`` writes it (with its ``409 list_changed``)."""

import os
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _app import make_client
from _synthetic import HAS_FFMPEG, make_clip

from zephyr.app.project import Project

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
BASE = "/api/train/lists/clips/labels"


def ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("videos") / "data"
    for group, rate in ((1, 3.0), (2, 4.0), (3, 2.5)):
        make_clip(folder, group, 1, rate_hz=rate)
    return folder


@pytest.fixture
def client(tmp_path, data):
    project = Project.open(tmp_path / "project", create=True)
    with make_client(tmp_path, project) as c:
        job = ok(
            c.post(
                "/api/train/lists", json={"name": "clips", "folder": data.as_posix()}
            )
        )
        assert c.zephyr.jobs.wait(job["job"]["id"], 120).state == "done"
        yield c


def saved(client) -> dict:
    return tomllib.loads((client.zephyr.project.root / "clips.toml").read_text())


def test_the_editor_loads_a_list(client):
    labels = ok(client.get(BASE))
    assert labels["name"] == "clips" and not labels["modified"]
    assert labels["default_detector"]["method"] == labels["list_events"]["method"]
    assert labels["band"] == [2.0, 15.0]
    assert [v["group"] for v in labels["videos"]] == ["1", "2", "3"]
    assert {d["name"] for d in labels["detectors"]} >= {
        "peak_detection",
        "adaptive_prominence",
    }
    params = {p["name"] for d in labels["detectors"] for p in d["params"]}
    assert "prominence_frac" in params
    assert len(labels["thresholds"]) == 9
    video = labels["videos"][0]
    assert (video["selection"], video["reviewed"], video["custom"]) == (
        None,
        False,
        False,
    )

    analysis = ok(client.get(f"{BASE}/videos/{video['key']}/analysis"))
    counts = analysis["counts"]
    assert 50 < counts["inhales"] < 70 and abs(counts["mean_rate"] - 3.0) < 0.3
    assert set(analysis["events"]) == {"t", "kind", "rate", "flagged"}
    assert set(analysis["events"]["kind"]) == {"inhale", "exhale"}
    assert analysis["origin"] > 90  # the clip's own clock; event times are from it
    assert 0 <= min(analysis["events"]["t"]) and max(analysis["events"]["t"]) < 22
    hist = analysis["rate_hist"]
    assert len(hist["inside"]) == len(hist["edges"]) - 1 == len(hist["outside"])

    trace = ok(client.get(f"{BASE}/videos/{video['key']}/trace", params={"px": 100}))
    assert len(trace["raw"]["t"]) <= 200 and len(trace["raw"]["lo"]) == len(
        trace["raw"]["t"]
    )
    assert trace["fs"] == pytest.approx(500, rel=0.01) and 20 < trace["duration"] < 23
    assert trace["markers"] is True and len(trace["inhale"]["t"]) > 50  # up to 60 s
    near = ok(
        client.get(
            f"{BASE}/videos/{video['key']}/trace", params={"t0": 2, "t1": 6, "px": 400}
        )
    )
    assert near["markers"] is True and len(near["inhale"]["t"]) >= 10
    assert all(2 <= t <= 6 for t in near["inhale"]["t"])


def test_a_detector_change_and_marks_save_into_the_list(client):
    first, second, third = ok(client.get(BASE))["videos"]
    params = {
        "highpass_hz": 1.0,
        "distance_s": 0.1,
        "prominence_frac": 0.3,
        "window_s": 1.5,
    }
    changed = ok(
        client.put(
            f"{BASE}/videos/{first['key']}/detector",
            json={"method": "adaptive_prominence", "params": params},
        )
    )
    assert changed["detector"]["custom"] and changed["dirty"]
    assert 0 < changed["took_ms"] < 5000
    # `changed` is the text the screen shows: the parameters off the method's defaults
    assert "prominence_frac=0.3" in changed["detector"]["changed"]
    row = next(v for v in ok(client.get(BASE))["videos"] if v["key"] == first["key"])
    assert row["changed"] == changed["detector"]["changed"]
    assert all(isinstance(v["changed"], str) for v in ok(client.get(BASE))["videos"])
    bad = client.put(
        f"{BASE}/videos/{first['key']}/detector",
        json={"method": "adaptive_prominence", "params": {"window_s": -1}},
    )
    assert (bad.status_code, bad.json()["reason"]) == (400, "bad_params")

    labels = ok(
        client.post(
            f"{BASE}/marks", json={"keys": [third["key"]], "selection": "exclude"}
        )
    )
    labels = ok(
        client.post(f"{BASE}/marks", json={"keys": [second["key"]], "reviewed": True})
    )
    assert labels["modified"]
    span = ok(
        client.post(
            f"{BASE}/videos/{second['key']}/spans",
            json={"kind": "exclude", "start": 4, "end": 6},
        )
    )
    assert span["spans"]["exclude"] == [[4.0, 6.0]] and span["can_undo"]
    assert span["counts"]["inhales"] < changed["counts"]["inhales"] + 40
    undone = ok(client.post(f"{BASE}/videos/{second['key']}/spans/undo"))
    assert undone["spans"]["exclude"] == []
    ok(client.post(f"{BASE}/videos/{second['key']}/spans", json={"start": 4, "end": 6}))
    ok(
        client.post(
            f"{BASE}/videos/{second['key']}/spans",
            json={"kind": "include", "start": 10, "end": 15},
        )
    )
    moved = ok(
        client.put(
            f"{BASE}/videos/{second['key']}/spans/include/0",
            json={"start": 9, "end": 15},
        )
    )
    assert moved["spans"]["include"] == [[9.0, 15.0]]

    out = ok(client.post(f"{BASE}/save", json={}))
    assert out["saved"] == 1 and not out["modified"]
    clips = saved(client)["clip"]
    assert clips[0]["events"]["params"]["prominence_frac"] == 0.3
    origin = moved["origin"]
    assert clips[1]["reviewed"] is True
    assert clips[1]["excluded"] == [
        [pytest.approx(origin + 4), pytest.approx(origin + 6)]
    ]
    assert clips[1]["included"] == [
        [pytest.approx(origin + 9), pytest.approx(origin + 15)]
    ]
    assert clips[2]["selection"] == "exclude"

    again = ok(client.post(f"{BASE}/reload"))
    assert again["videos"][0]["custom"] and again["videos"][2]["selection"] == "exclude"
    assert again["videos"][1]["spans"] == {"exclude": 1, "include": 1}
    shown = ok(client.get(f"{BASE}/videos/{second['key']}/analysis"))["spans"]
    assert shown["exclude"] == [[pytest.approx(4), pytest.approx(6)]]


def test_save_never_writes_over_a_change_on_disk_without_asking(client):
    key = ok(client.get(BASE))["videos"][0]["key"]
    ok(client.post(f"{BASE}/marks", json={"keys": [key], "reviewed": True}))
    path = client.zephyr.project.root / "clips.toml"
    path.write_text(path.read_text() + "\n# edited elsewhere\n")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    refused = client.post(f"{BASE}/save", json={})
    assert (refused.status_code, refused.json()["reason"]) == (409, "list_changed")
    assert "reviewed" not in saved(client)["clip"][0]
    ok(client.post(f"{BASE}/save", json={"overwrite": True}))
    assert saved(client)["clip"][0]["reviewed"] is True
    assert "# edited elsewhere" in path.read_text()  # Save edits the list in place


def test_bulk_tools_metrics_and_suggestions(client):
    videos = ok(client.get(BASE))["videos"]
    keys = [v["key"] for v in videos]
    labels = ok(
        client.post(
            f"{BASE}/detector",
            json={"method": "peak_detection", "params": {}, "keys": keys[:2]},
        )
    )
    assert [v["method"] for v in labels["videos"]][:2] == ["peak_detection"] * 2
    labels = ok(client.post(f"{BASE}/auto"))
    assert not any(v["custom"] for v in labels["videos"])
    assert ok(client.get(f"{BASE}/work")) is None  # nothing running now

    metrics = ok(client.get(f"{BASE}/metrics"))
    assert len(metrics["rows"]) == 3 and metrics["used"] == 3
    assert set(metrics["metrics"]) <= set(metrics["mean"])

    missing = client.get(f"{BASE}/suggestions")
    assert (missing.status_code, missing.json()["reason"]) == (404, "no_suggestions")
    found = ok(client.post(f"{BASE}/suggestions", json={"thresholds": {}}))
    assert len(found["rows"]) == 3 and found["include"] + found["exclude"] == 3
    assert ok(client.get(f"{BASE}/suggestions"))["rows"] == found["rows"]
    refused = client.post(f"{BASE}/suggestions", json={"thresholds": {"nope": 1}})
    assert refused.status_code == 400
    applied = client.post(f"{BASE}/suggestions/apply")
    if found["include"]:
        assert ok(applied)["changed"] >= 0
    else:  # never every clip out: refused, with its message
        assert applied.status_code == 400 and "every clip" in applied.json()["detail"]

    ok(client.post(f"{BASE}/videos/{keys[0]}/spans", json={"start": 1, "end": 2}))
    cleared = ok(client.post(f"{BASE}/spans/clear", json={"unreviewed": True}))
    assert cleared["cleared"] >= 1 and cleared["videos"][0]["spans"]["exclude"] == 0
    # The bulk tools say what they did in the log drawer.
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert any(t.startswith("Suggested for clips.toml: include") for t in texts)
    assert any(t.startswith("Cleared the spans of") for t in texts)

    ok(client.post(f"{BASE}/marks", json={"keys": keys, "selection": "include"}))
    removed = ok(client.post(f"{BASE}/videos/remove", json={"keys": [keys[2]]}))
    assert len(removed["videos"]) == 2 and removed["removed"]


def test_unknown_videos_and_lists(client):
    assert client.get(f"{BASE}/videos/nope/analysis").status_code == 404
    assert client.get("/api/train/lists/other/labels").status_code == 404


def test_a_draft_asked_for_at_once_is_made_once(tmp_path, monkeypatch):
    """Two requests opening a list together share one draft: neither replaces the
    other's (and its edits) with a draft of its own."""
    import threading
    import time
    from types import SimpleNamespace

    from zephyr.app import labels

    path = tmp_path / "clips.toml"
    path.write_text("")
    made = []

    class Slow:
        def __init__(self, listed):
            made.append(self)
            time.sleep(0.3)
            self.modified = False

    monkeypatch.setattr(labels, "TuneState", Slow)
    shelf = labels.Labels(None, SimpleNamespace(path=lambda name: path))
    found = []
    threads = [
        threading.Thread(target=lambda: found.append(shelf.draft("clips")))
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(found) == 3 and len(made) == 1
    assert all(d is found[0] for d in found)

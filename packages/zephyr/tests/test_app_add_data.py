"""Add data: one recording added by its files (the Videos step's Add data, on a Train
list and on a Measure set), every field written explicitly; and the frame rate a
video's metadata states, which the app offers the user to check."""

import os
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _app import make_client
from _clipfiles import write_list
from _synthetic import HAS_FFMPEG, make_clip, write_video

from zephyr.app.project import Project
from zephyr.clips import add_clip
from zephyr.video import _rate, probe_frame_rate

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")


def ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def finished(client, response, timeout: float = 600):
    job = ok(response)["job"]
    record = client.zephyr.jobs.wait(job["id"], timeout)
    assert record.state == "done", "\n".join(record.lines[-40:])
    return record


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    """A clip named as the default ``[derive]`` expects, and one recording named as
    nothing does: ``odd/mouse A day1.mp4`` with ``times.csv`` and ``breath.csv``."""
    root = tmp_path_factory.mktemp("videos")
    make_clip(root / "data", 1, 1)
    odd = root / "odd"
    make_clip(odd, 7, 1, table="csv")
    (odd / "video_face_7_part_1.mp4").rename(odd / "mouse A day1.mp4")
    (odd / "video_face_7_part_1.csv").rename(odd / "times.csv")
    (odd / "thermistor_7_part_1.csv").rename(odd / "breath.csv")
    pd.DataFrame({"Time": [0.0, 1.0], "Value": [1.0, 2.0]}).to_csv(
        odd / "no-signal.csv", index=False
    )
    shutil.copy(odd / "mouse A day1.mp4", odd / "bare.mp4")  # no timestamps
    return root


@pytest.fixture
def client(tmp_path, data):
    project = Project.open(tmp_path / "project", create=True)
    write_list(project.root / "clips.toml", [data / "data/video_face_1_part_1.mp4"])
    sets = project.predictions_dir / "mice"
    write_list(sets / "videos.toml", [data / "data/video_face_1_part_1.mp4"])
    with make_client(tmp_path, project) as c:
        yield c


def last_clip(path: Path) -> dict:
    return tomllib.loads(path.read_text())["clip"][-1]


def test_a_recording_goes_in_with_its_session_sensor_and_timestamps(client, data):
    path = client.zephyr.project.root / "clips.toml"
    odd = data / "odd"
    body = {
        "video": (odd / "mouse A day1.mp4").as_posix(),
        "group": "day1",
        "thermistor": (odd / "breath.csv").as_posix(),
        "timestamps": (odd / "times.csv").as_posix(),
    }
    record = finished(client, client.post("/api/train/lists/clips/clip", json=body))
    assert record.label == "Reading the videos added to clips"  # as Add videos
    rel = Path(os.path.relpath(odd, path.parent))
    assert last_clip(path) == {
        "video": (rel / "mouse A day1.mp4").as_posix(),
        "group": "day1",
        "timestamps": (rel / "times.csv").as_posix(),
        "thermistor": (rel / "breath.csv").as_posix(),
    }
    rows = ok(client.get("/api/train/lists/clips/boxes"))["videos"]
    assert [(v["group"], v["sensor"], v["timestamps"]) for v in rows] == [
        ("1", True, True),
        ("day1", True, True),
    ]
    groups = ok(client.get("/api/train/lists/clips/groups"))["groups"]
    assert [g["name"] for g in groups] == ["1", "day1"]


def test_a_recording_on_a_frame_rate_without_a_sensor(client, data):
    path = client.zephyr.project.root / "clips.toml"
    body = {"video": (data / "odd/bare.mp4").as_posix(), "frame_rate": 59.94}
    finished(client, client.post("/api/train/lists/clips/clip", json=body))
    entry = last_clip(path)
    # The session defaults to the stem; no sensor is ``false``, as Add videos writes.
    assert entry["group"] == "bare" and entry["thermistor"] is False
    assert entry["frame_rate"] == 59.94 and "timestamps" not in entry


def test_add_data_refuses_and_leaves_the_list_as_it_was(client, data):
    path = client.zephyr.project.root / "clips.toml"
    before = path.read_text()
    url = "/api/train/lists/clips/clip"
    listed = data / "data/video_face_1_part_1.mp4"
    odd = data / "odd"
    video = (odd / "mouse A day1.mp4").as_posix()
    stamps = (odd / "times.csv").as_posix()

    def refused(body, status=400, reason=None):
        response = client.post(url, json=body)
        assert response.status_code == status, response.text
        if reason:
            assert response.json()["reason"] == reason
        assert path.read_text() == before

    # A video in the list already, by any spelling of its path (config.canonical).
    again = (listed.parent / "." / listed.name).as_posix()
    refused({"video": again, "timestamps": stamps}, reason="listed")
    refused({"video": "rel/x.mp4", "frame_rate": 30})
    refused({"video": f"{odd.as_posix()}/../odd/bare.mp4", "frame_rate": 30})
    refused({"video": (odd / "none.mp4").as_posix(), "frame_rate": 30}, 404)
    refused({"video": video}, reason="no_timestamps")
    refused({"video": video, "timestamps": stamps, "frame_rate": 30})
    refused({"video": video, "frame_rate": 0})
    refused({"video": video, "timestamps": "../times.csv"})
    sensor = (odd / "no-signal.csv").as_posix()
    refused(
        {"video": video, "timestamps": stamps, "thermistor": sensor}, 400, "bad_table"
    )
    refused(
        {
            "video": video,
            "timestamps": (odd / "breath.csv").as_posix(),
            "thermistor": sensor,
        },
        400,
        "bad_table",
    )
    assert not list(path.parent.glob(".*.tmp"))


def test_the_list_is_replaced_only_when_it_loads(tmp_path, data):
    video = data / "data/video_face_1_part_1.mp4"
    path = write_list(tmp_path / "clips.toml", [video])
    before = path.read_text()
    with pytest.raises(ValueError, match="more than once"):
        add_clip(path, video, group="1", thermistor=None, frame_rate=60.0)
    with pytest.raises(ValueError, match="one of them"):
        add_clip(path, data / "odd/bare.mp4", group="b", thermistor=None)
    assert path.read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clips.toml"]


def test_a_measure_set_takes_a_video_by_its_files(client, data):
    path = client.zephyr.project.predictions_dir / "mice" / "videos.toml"
    body = {"video": (data / "odd/bare.mp4").as_posix(), "frame_rate": 30}
    finished(client, client.post("/api/measure/sets/mice/clip", json=body))
    entry = last_clip(path)
    assert entry["group"] == "bare" and entry["thermistor"] is False
    assert entry["frame_rate"] == 30
    body = {
        "video": (data / "odd/mouse A day1.mp4").as_posix(),
        "timestamps": (data / "odd/times.csv").as_posix(),
    }
    finished(client, client.post("/api/measure/sets/mice/clip", json=body))
    entry = last_clip(path)
    assert entry["timestamps"].endswith("odd/times.csv") and "frame_rate" not in entry
    again = client.post("/api/measure/sets/mice/clip", json=body)
    assert again.status_code == 400 and again.json()["reason"] == "listed"
    assert client.post("/api/measure/sets/nope/clip", json=body).status_code == 404


def test_add_data_and_the_frame_rate_need_the_token(client, data):
    video = (data / "odd/bare.mp4").as_posix()
    anonymous = {"Authorization": ""}
    for method, url, body in (
        ("post", "/api/train/lists/clips/clip", {"video": video, "frame_rate": 30}),
        ("post", "/api/measure/sets/mice/clip", {"video": video, "frame_rate": 30}),
        ("get", f"/api/files/frame-rate?path={video}", None),
    ):
        response = client.request(method, url, json=body, headers=anonymous)
        assert response.status_code == 401


def test_the_frame_rate_a_video_states(client, tmp_path):
    frames = np.full((12, 16, 16), 80, np.uint8)
    video = tmp_path / "ntsc.mp4"
    write_video(video, frames, fps="60000/1001")
    assert probe_frame_rate(video) == pytest.approx(59.94, abs=0.01)
    got = ok(client.get("/api/files/frame-rate", params={"path": video.as_posix()}))
    assert got["frame_rate"] == pytest.approx(59.94, abs=0.01)
    text = tmp_path / "notes.txt"
    text.write_text("not a video")
    got = ok(client.get("/api/files/frame-rate", params={"path": text.as_posix()}))
    assert got["frame_rate"] is None  # nothing stated: the field stays empty
    gone = client.get(
        "/api/files/frame-rate", params={"path": (tmp_path / "x.mp4").as_posix()}
    )
    assert gone.status_code == 404
    relative = client.get("/api/files/frame-rate", params={"path": "x.mp4"})
    assert relative.status_code == 400


def test_a_stated_rate_is_read_as_a_fraction():
    assert _rate("60000/1001") == pytest.approx(59.94, abs=0.01)
    assert _rate("30") == 30
    for missing in ("0/0", "", "N/A", "1/0", "-5/1"):
        assert _rate(missing) is None

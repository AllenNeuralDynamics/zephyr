"""Add data: one recording added by its files (the Videos step's Add data, on a Train
list and on a Measure set), every field written explicitly; and what it prefills on
picking a video: the frame rate its metadata states, for the user to check, and the
timestamps and sensor files next to it by the standard naming."""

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


def test_add_data_and_its_probe_need_the_token(client, data):
    video = (data / "odd/bare.mp4").as_posix()
    anonymous = {"Authorization": ""}
    for method, url, body in (
        ("post", "/api/train/lists/clips/clip", {"video": video, "frame_rate": 30}),
        ("post", "/api/measure/sets/mice/clip", {"video": video, "frame_rate": 30}),
        ("get", f"/api/train/lists/clips/recording?path={video}", None),
        ("get", f"/api/measure/sets/mice/recording?path={video}", None),
    ):
        response = client.request(method, url, json=body, headers=anonymous)
        assert response.status_code == 401


def test_the_frame_rate_a_video_states(client, tmp_path):
    frames = np.full((12, 16, 16), 80, np.uint8)
    video = tmp_path / "ntsc.mp4"
    write_video(video, frames, fps="60000/1001")
    assert probe_frame_rate(video) == pytest.approx(59.94, abs=0.01)
    url = "/api/train/lists/clips/recording"
    got = ok(client.get(url, params={"path": video.as_posix()}))
    assert got["frame_rate"] == pytest.approx(59.94, abs=0.01)
    text = tmp_path / "notes.txt"
    text.write_text("not a video")
    got = ok(client.get(url, params={"path": text.as_posix()}))
    assert got["frame_rate"] is None  # nothing stated: the field stays empty
    gone = client.get(url, params={"path": (tmp_path / "x.mp4").as_posix()})
    assert gone.status_code == 404
    assert client.get(url, params={"path": "x.mp4"}).status_code == 400
    dotted = f"{tmp_path.as_posix()}/../{tmp_path.name}/ntsc.mp4"
    assert client.get(url, params={"path": dotted}).status_code == 400
    nope = "/api/train/lists/nope/recording"
    assert client.get(nope, params={"path": video.as_posix()}).status_code == 404
    nope = "/api/measure/sets/nope/recording"
    assert client.get(nope, params={"path": video.as_posix()}).status_code == 404


def touch(folder: Path, *names: str) -> Path:
    """Empty files in *folder*: found by name only, never read."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")
    return folder


def found(client, url: str, video: Path) -> tuple[str | None, str | None]:
    got = ok(client.get(url, params={"path": video.as_posix()}))
    assert got["frame_rate"] is None  # not a video: nothing stated
    return got["timestamps"], got["thermistor"]


LIST = "/api/train/lists/clips/recording"
SET = "/api/measure/sets/mice/recording"


def test_a_list_s_own_naming_finds_the_timestamps_and_the_sensor(
    client, data, tmp_path
):
    rig = touch(tmp_path / "rig", "m1 day.avi", "m1 day_t.csv", "m1 day_breath.csv")
    derive = (
        '[derive]\npattern = "(?P<group>.+)"\n'
        'timestamps = "{stem}_t.csv"\nthermistor = "{stem}_breath.csv"\n'
    )
    write_list(
        client.zephyr.project.root / "named.toml",
        [data / "data/video_face_1_part_1.mp4"],
        extra=derive,
    )
    url = "/api/train/lists/named/recording"
    assert found(client, url, rig / "m1 day.avi") == (
        (rig / "m1 day_t.csv").resolve().as_posix(),
        (rig / "m1 day_breath.csv").resolve().as_posix(),
    )
    # The default naming does not know these names.
    assert found(client, LIST, rig / "m1 day.avi") == (None, None)


def test_the_default_naming_parquet_first_then_csv(client, tmp_path):
    rig = touch(
        tmp_path / "rig",
        "video_face_3_part_2.avi",
        "video_face_3_part_2.parquet",
        "thermistor_3_part_2.parquet",
        "x.avi",
        "x.csv",
        "y.avi",
        "y.parquet",
        "y.csv",
        "z.avi",
        "z_timestamps.csv",  # a "similar" name is never guessed
    )
    rig = rig.resolve()
    named = rig / "video_face_3_part_2.avi"
    assert found(client, LIST, named) == (
        (rig / "video_face_3_part_2.parquet").as_posix(),
        (rig / "thermistor_3_part_2.parquet").as_posix(),
    )
    # A Measure set has no sensor.
    assert found(client, SET, named) == (
        (rig / "video_face_3_part_2.parquet").as_posix(),
        None,
    )
    assert found(client, LIST, rig / "x.avi") == ((rig / "x.csv").as_posix(), None)
    assert found(client, LIST, rig / "y.avi") == ((rig / "y.parquet").as_posix(), None)
    assert found(client, LIST, rig / "z.avi") == (None, None)
    assert found(client, SET, rig / "z.avi") == (None, None)


def test_a_stated_rate_is_read_as_a_fraction():
    assert _rate("60000/1001") == pytest.approx(59.94, abs=0.01)
    assert _rate("30") == 30
    for missing in ("0/0", "", "N/A", "1/0", "-5/1"):
        assert _rate(missing) is None

"""The browser app's Train lists: videos added to a list and taken out of it (the
Videos step's Add videos and Remove), as a Measure set's are."""

import tomllib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _app import make_client
from _synthetic import CSV_DERIVE, HAS_FFMPEG, make_clip

from zephyr.app.project import Project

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
    """Two sessions in one folder; a third (no sensor) and an unstamped video beside."""
    root = tmp_path_factory.mktemp("videos")
    for group in (1, 2):
        make_clip(root / "data", group, 1)
    make_clip(root / "more", 3, 1, thermistor=False)
    unstamped = make_clip(root / "bare", 4, 1)
    unstamped.with_suffix(".parquet").unlink()
    return root


@pytest.fixture
def client(tmp_path):
    project = Project.open(tmp_path / "project", create=True)
    with make_client(tmp_path, project) as c:
        yield c


def test_add_and_remove_videos(client, data):
    # ``clips scan`` takes no video without its sensor file: said before any job.
    unsensed = {"name": "clips", "folder": (data / "more").as_posix()}
    refused = client.post("/api/train/lists", json=unsensed)
    assert refused.status_code == 400 and refused.json()["reason"] == "no_sensor"
    assert refused.json()["videos"] == ["video_face_3_part_1.mp4"]
    assert not (client.zephyr.project.root / "clips.toml").exists()

    body = {"name": "clips", "folder": (data / "data").as_posix()}
    finished(client, client.post("/api/train/lists", json=body))
    path = client.zephyr.project.root / "clips.toml"
    url = "/api/train/lists/clips"

    video = (data / "more" / "video_face_3_part_1.mp4").as_posix()
    record = finished(client, client.post(f"{url}/videos", json={"paths": [video]}))
    assert record.label == "Reading the videos added to clips"
    boxes = ok(client.get(f"{url}/boxes"))
    assert [(v["group"], v["sensor"]) for v in boxes["videos"]] == [
        ("1", True),
        ("2", True),
        ("3", False),
    ]
    assert boxes["missing"] == []

    again = client.post(f"{url}/videos", json={"paths": [video]})
    assert again.status_code == 400 and "already" in again.json()["detail"]
    bare = (data / "bare" / "video_face_4_part_1.mp4").as_posix()
    refused = client.post(f"{url}/videos", json={"paths": [bare]})
    assert refused.json()["reason"] == "no_timestamps"
    finished(
        client, client.post(f"{url}/videos", json={"paths": [bare], "frame_rate": 30})
    )
    doc = tomllib.loads(path.read_text())
    assert doc["clip"][-1]["frame_rate"] == 30
    assert (
        client.post(f"{url}/videos", json={"paths": ["rel/x.mp4"]}).status_code == 400
    )

    keys = [v["key"] for v in ok(client.get(f"{url}/boxes"))["videos"]]
    boxes = ok(client.post(f"{url}/videos/remove", json={"keys": keys[2:]}))
    assert [v["group"] for v in boxes["videos"]] == ["1", "2"]
    assert len(tomllib.loads(path.read_text())["clip"]) == 2
    assert (data / "more" / "video_face_3_part_1.mp4").is_file()
    every = client.post(f"{url}/videos/remove", json={"keys": keys[:2]})
    assert every.status_code == 400
    unknown = client.post(f"{url}/videos/remove", json={"keys": ["nope"]})
    assert unknown.status_code == 404


def test_videos_with_and_without_a_sensor_go_in_together_or_not_at_all(
    client, data, monkeypatch
):
    from zephyr import clips

    body = {"name": "clips", "folder": (data / "data").as_posix(), "glob": "*_1_*.mp4"}
    finished(client, client.post("/api/train/lists", json=body))
    path = client.zephyr.project.root / "clips.toml"
    before = path.read_text()
    names = sorted(p.name for p in path.parent.iterdir())
    real, calls = clips.update_clip_list, []

    def second_fails(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise ValueError("the second write")
        return real(*args, **kwargs)

    monkeypatch.setattr(clips, "update_clip_list", second_fails)
    paths = [
        (data / "data" / "video_face_2_part_1.mp4").as_posix(),
        (data / "more" / "video_face_3_part_1.mp4").as_posix(),
    ]
    refused = client.post("/api/train/lists/clips/videos", json={"paths": paths})
    assert refused.status_code == 400 and "unchanged" in refused.json()["detail"]
    assert path.read_text() == before
    assert sorted(p.name for p in path.parent.iterdir()) == names  # no leftovers
    monkeypatch.setattr(clips, "update_clip_list", real)
    finished(
        client, client.post("/api/train/lists/clips/videos", json={"paths": paths})
    )
    doc = tomllib.loads(path.read_text())
    assert [c.get("thermistor", True) for c in doc["clip"]] == [True, True, False]


def test_a_list_of_csv_clips_shows_each_ones_duration(client, tmp_path):
    for group in (1, 2):
        make_clip(tmp_path / "csv", group, 1, table="csv", seconds=6.0)
    naming = tomllib.loads(CSV_DERIVE)["derive"]
    body = {"name": "csv", "folder": (tmp_path / "csv").as_posix()} | naming
    finished(client, client.post("/api/train/lists", json=body))
    rows = ok(client.get("/api/train/lists/csv/boxes"))["videos"]
    assert [(v["sensor"], v["timestamps"]) for v in rows] == [(True, True)] * 2
    assert [v["duration"] for v in rows] == [pytest.approx(359 / 60)] * 2

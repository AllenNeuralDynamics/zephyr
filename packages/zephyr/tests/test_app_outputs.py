"""The served app's listing of a set's output folder (``See output folder``): files
only, predictions first, each with its video and whether that video is still in the
set; read-only."""

from datetime import datetime

import pytest

pytest_plugins = ["_app"]

from zephyr.app.state import posix

LIST = """\
# For predicting with best.pt.
[preprocess]
target_size = [64, 48]

[derive]
pattern = "(?P<group>.+)"
thermistor = "{{stem}}.thermistor.parquet"

[[clip]]
video = "{folder}/a.mp4"
thermistor = false

[[clip]]
video = "{folder}/b.mp4"
thermistor = false
"""


@pytest.fixture
def folder(client, tmp_path):
    """A set ``mice`` of videos a and b: a predicted with its report, b not, and the
    files of a video taken out of the list (``gone``) still there."""
    videos = tmp_path / "videos"
    videos.mkdir()
    out = client.zephyr.project.predictions_dir / "mice"
    out.mkdir(parents=True)
    (out / "videos.toml").write_text(LIST.format(folder=videos.as_posix()))
    for name, size in (
        ("a.prediction.parquet", 300),
        ("a.qc.json", 20),
        ("gone.prediction.parquet", 7),
        ("gone.qc.json", 5),
        ("predictions.json", 11),
        ("crops.json", 3),
        ("notes.txt", 1),
        (".hidden", 1),
    ):
        (out / name).write_bytes(b"x" * size)
    (out / "sub").mkdir()
    (out / "sub" / "c.prediction.parquet").write_bytes(b"x")
    return out


def outputs(client, name="mice"):
    response = client.get(f"/api/measure/sets/{name}/outputs")
    assert response.status_code == 200, response.text
    return response.json()


def test_the_outputs_list_predictions_first_with_their_video(client, folder):
    before = sorted(p.name for p in folder.rglob("*"))
    got = outputs(client)
    assert got["folder"] == posix(folder)
    names = [f["name"] for f in got["files"]]
    assert names == [
        "a.prediction.parquet",
        "gone.prediction.parquet",
        "a.qc.json",
        "gone.qc.json",
        "predictions.json",
        "crops.json",
        "videos.toml",
        "notes.txt",
    ]  # no hidden file, no folder, nothing from a subfolder
    by = {f["name"]: f for f in got["files"]}
    assert by["a.prediction.parquet"] | {"modified": None} == {
        "name": "a.prediction.parquet",
        "kind": "prediction",
        "size": 300,
        "modified": None,
        "stem": "a",
        "listed": True,
    }
    # a video taken out of the list keeps its files: shown, marked, not hidden
    assert (by["gone.prediction.parquet"]["stem"], by["gone.qc.json"]["listed"]) == (
        "gone",
        False,
    )
    assert by["a.qc.json"]["kind"] == "report"
    assert (by["predictions.json"]["kind"], by["predictions.json"]["stem"]) == (
        "settings",
        None,
    )
    assert by["predictions.json"]["listed"] is None
    assert by["videos.toml"]["kind"] == by["crops.json"]["kind"] == "list"
    assert by["notes.txt"]["kind"] == "other"
    stamp = datetime.fromisoformat(by["a.qc.json"]["modified"])
    assert stamp.tzinfo is not None
    assert abs(stamp.timestamp() - (folder / "a.qc.json").stat().st_mtime) < 1
    assert sorted(p.name for p in folder.rglob("*")) == before  # read-only


def test_a_set_not_predicted_lists_no_prediction(client, folder):
    for path in folder.glob("*"):
        if path.is_file() and path.name != "videos.toml":
            path.unlink()
    got = outputs(client)
    assert [f["kind"] for f in got["files"]] == ["list"]


def test_a_list_that_does_not_load_leaves_membership_unknown(client, folder):
    (folder / "videos.toml").write_text("[preprocess\n")
    by = {f["name"]: f for f in outputs(client)["files"]}
    assert by["a.prediction.parquet"]["stem"] == "a"
    assert by["a.prediction.parquet"]["listed"] is None


def test_the_outputs_route_is_guarded(client, folder):
    url = "/api/measure/sets/mice/outputs"
    assert client.get(url, headers={"Authorization": ""}).status_code == 401
    assert client.get(url, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/api/measure/sets/..x/outputs").status_code == 400
    assert client.get("/api/measure/sets/nope/outputs").status_code == 404
    client.zephyr.project = None
    no_project = client.get(url)
    assert (no_project.status_code, no_project.json()["reason"]) == (400, "no_project")

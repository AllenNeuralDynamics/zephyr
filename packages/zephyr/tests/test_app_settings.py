"""The browser app's settings routes: the guided tours' state, kept in the user's
config file beside the recent projects."""

import json

import pytest

pytest_plugins = ["_app"]

from _app import make_client

from zephyr.app.state import TourSettings, read_tours


def test_the_tours_routes_need_the_token(client):
    bare = {"Authorization": ""}
    assert client.get("/api/settings/tours", headers=bare).status_code == 401
    put = client.put("/api/settings/tours", json={}, headers=bare)
    assert put.status_code == 401
    assert put.json()["reason"] == "token"
    wrong = {"Authorization": "Bearer nope"}
    assert client.get("/api/settings/tours", headers=wrong).status_code == 401


def test_a_first_launch_has_the_defaults(client):
    got = client.get("/api/settings/tours")
    assert got.status_code == 200
    assert got.json() == {"offered": False, "auto": True, "seen": []}
    assert not client.zephyr.recent_file.exists()  # reading writes nothing


def test_the_tours_round_trip_and_keep_the_other_keys(client):
    path = client.zephyr.recent_file
    path.write_text(json.dumps({"recent": [], "other": {"kept": 1}}), encoding="utf-8")
    body = {"offered": True, "auto": False, "seen": ["welcome", "train-snout"]}
    put = client.put("/api/settings/tours", json=body)
    assert put.status_code == 200
    assert put.json() == body
    assert client.get("/api/settings/tours").json() == body
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["other"] == {"kept": 1}
    assert saved["recent"] == []
    assert saved["tours"] == body


def test_opening_a_project_keeps_the_tours(client, tmp_path):
    body = {"offered": True, "auto": True, "seen": ["review"]}
    client.put("/api/settings/tours", json=body)
    opened = client.post(
        "/api/project/open", json={"path": (tmp_path / "project").as_posix()}
    )
    assert opened.status_code == 200
    saved = json.loads(client.zephyr.recent_file.read_text(encoding="utf-8"))
    assert saved["tours"] == body
    assert saved["recent"][0]["name"] == "project"


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[1, 2]",
        json.dumps({"tours": "x"}),
        json.dumps({"tours": {"seen": [3]}}),
    ],
)
def test_a_corrupt_file_reads_as_the_defaults_and_is_written_again(tmp_path, text):
    path = tmp_path / "app.json"
    path.write_text(text, encoding="utf-8")
    with make_client(tmp_path, None) as client:
        assert client.get("/api/settings/tours").json() == TourSettings().model_dump()
        body = {"offered": True, "auto": True, "seen": ["labels"]}
        assert client.put("/api/settings/tours", json=body).status_code == 200
    assert read_tours(path).model_dump() == body


def test_a_missing_folder_is_made(tmp_path):
    path = tmp_path / "config" / "zephyr" / "app.json"
    with make_client(tmp_path, None) as client:
        client.zephyr.recent_file = path
        body = {"offered": True, "auto": False, "seen": []}
        assert client.put("/api/settings/tours", json=body).json() == body
    assert json.loads(path.read_text(encoding="utf-8"))["tours"] == body


@pytest.mark.parametrize(
    "body",
    [
        {"seen": ["../x"]},
        {"seen": ["Welcome"]},
        {"seen": ["a" * 41]},
        {"seen": [f"t{i}" for i in range(101)]},
        {"auto": "sometimes"},
    ],
)
def test_a_bad_body_is_refused(client, body):
    put = client.put("/api/settings/tours", json=body)
    assert put.status_code == 400
    assert isinstance(put.json()["detail"], str)
    assert not client.zephyr.recent_file.exists()


def test_a_missing_field_keeps_its_default(client):
    put = client.put("/api/settings/tours", json={"offered": True})
    assert put.json() == {"offered": True, "auto": True, "seen": []}

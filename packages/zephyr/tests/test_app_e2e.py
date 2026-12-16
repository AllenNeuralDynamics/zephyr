"""The browser app's Measure path as its front end walks it, through the HTTP API alone:
open a project, choose videos, place a crop, place the rest, predict (answering both
questions), review the trace, its windows and quality control, and export.

``test_app_measure.py`` holds the edge cases; this is the one story."""

import io
import time
import zipfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _app import make_client
from _synthetic import HAS_FFMPEG
from test_app_measure import STEMS, checkpoint, png, trained, videos  # noqa: F401

from zephyr.app.measure import PREDICTION_SUFFIX, QC_SUFFIX

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")

ENDED = {"done", "failed", "cancelled"}


def ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def follow(client, started: dict, timeout: float = 600) -> dict:
    """Poll ``/api/jobs`` until the job ends, as the status bar does; it must be done."""
    job = started["job"]
    deadline = time.monotonic() + timeout
    while job["state"] not in ENDED:
        assert time.monotonic() < deadline, f"{job['label']} still {job['state']}"
        time.sleep(0.2)
        job = next(j for j in ok(client.get("/api/jobs")) if j["id"] == job["id"])
    if job["state"] != "done":
        log = ok(client.get(f"/api/jobs/{job['id']}/log"))["lines"]
        pytest.fail("\n".join(log[-40:]))
    return job


def predict(client, name: str, answers: dict[str, dict]) -> tuple[dict, list[str]]:
    """``POST predict``, answering each ``409`` with *answers*' confirming fields, as
    the Snout screen's dialogs do; the started job and the questions asked."""
    body: dict = {}
    asked: list[str] = []
    while True:
        response = client.post(f"/api/measure/sets/{name}/predict", json=body)
        if response.status_code != 409:
            return ok(response), asked
        reason = response.json()["reason"]
        assert reason not in asked, f"asked {reason!r} twice"
        asked.append(reason)
        body |= answers[reason]


def test_the_measure_path_through_the_api(trained, tmp_path):  # noqa: F811
    folder = videos(trained, tmp_path / "videos")
    root = tmp_path / "project"
    root.mkdir()
    with make_client(tmp_path, None) as client:
        assert ok(client.get("/api/session"))["project"] is None

        # Welcome: a new folder is made a project only once the user agrees.
        response = client.post("/api/project/open", json={"path": root.as_posix()})
        assert (response.status_code, response.json()["reason"]) == (
            409,
            "not_a_project",
        )
        body = {"path": root.as_posix(), "create": True}
        project = ok(client.post("/api/project/open", json=body))
        assert project["sets"] == []
        assert ok(client.get("/api/session"))["project"]["root"] == project["root"]

        # Videos: preview the folder, then make the set from it.
        found = ok(
            client.post("/api/measure/preview", json={"folder": folder.as_posix()})
        )["videos"]
        assert [(v["name"], v["has_timestamps"]) for v in found] == [
            (f"{s}.mp4", True) for s in STEMS
        ]
        body = {
            "name": "videos",
            "folder": folder.as_posix(),
            "checkpoint": checkpoint(trained),
        }
        job = follow(client, ok(client.post("/api/measure/sets", json=body)))
        assert job["label"] == "Reading the videos of videos"
        sets = ok(client.get("/api/session"))["project"]["sets"]
        made = {"name": "videos", "videos": 2, "placed": 0, "predicted": 0}
        assert sets == [made | {"checkpoint": checkpoint(trained)}]

        # Snout: one crop by hand on its frame, the other placed automatically.
        measured = ok(client.get("/api/measure/sets/videos"))
        first, second = measured["videos"]
        width, height = measured["frame"]
        frame = png(client.get(f"/api/measure/sets/videos/frames/{first['key']}.png"))
        assert frame.shape[:2] == (height, width)
        centre = {"cx": width // 2, "cy": height // 2}
        row = ok(
            client.put(f"/api/measure/sets/videos/boxes/{first['key']}", json=centre)
        )
        assert (row["placed"], row["by"]) == (True, "user")
        rows = ok(client.post("/api/measure/sets/videos/boxes/auto"))["videos"]
        assert [(r["placed"], r["by"]) for r in rows] == [
            (True, "user"),
            (True, "auto"),
        ]
        assert rows[1]["key"] == second["key"]

        # Predict: keeping the frames asks first; a fresh set has nothing to replace.
        answers = {
            "predictions_exist": {"restart": True},
            "cache_space": {"confirm_cache": True},
        }
        started, asked = predict(client, "videos", answers)
        assert asked == ["cache_space"]
        job = follow(client, started)
        assert job["label"] == "Predicting breathing in videos"
        rows = ok(client.get("/api/measure/sets/videos"))["videos"]
        assert [(r["predicted"], r["has_qc"]) for r in rows] == [(True, True)] * 2

        # Review: the trace, a crop at the playhead, the windows and quality control.
        stem = STEMS[0]
        trace = ok(client.get(f"/api/measure/sets/videos/videos/{stem}/trace?px=300"))
        assert 0 < len(trace["t"]) <= 600 and trace["duration"] > 0
        assert len(trace["lo"]) == len(trace["hi"]) == len(trace["t"])
        crop = png(client.get(f"/api/measure/sets/videos/videos/{stem}/crop?t=1"))
        assert crop.shape == (measured["box_size"], measured["box_size"])
        quality = ok(client.get("/api/measure/sets/videos/quality"))
        assert quality["has_reference"] is True
        shown = quality["measures"][0]["name"]
        assert {
            r["stem"] for r in quality["rows"][shown] if r["kind"] == "video"
        } == set(STEMS)
        url = f"/api/measure/sets/videos/videos/{stem}/windows?measure={shown}"
        windows = ok(client.get(url))["windows"]
        assert windows and all(w["start"] < w["end"] for w in windows)

        # Export: one prediction and one report per video.
        exported = client.get("/api/measure/sets/videos/export.zip")
        assert exported.status_code == 200
        names = zipfile.ZipFile(io.BytesIO(exported.content)).namelist()
        assert sorted(names) == sorted(
            [f"{s}{PREDICTION_SUFFIX}" for s in STEMS]
            + [f"{s}{QC_SUFFIX}" for s in STEMS]
        )

        # Predicting again asks whether to replace; "only the new ones" has none.
        started, asked = predict(
            client, "videos", {"predictions_exist": {"restart": False}}
        )
        assert asked == ["predictions_exist"]
        follow(client, started)

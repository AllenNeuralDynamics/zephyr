"""The browser app's Measure path through its HTTP API, on a tiny real run (ffmpeg,
CPU): a set made from a folder of videos, its crops placed, predicted, its traces,
crops, quality control and export."""

import hashlib
import io
import json
import os
import shutil
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest
from _synthetic import HAS_FFMPEG, make_dataset, write_experiment

pytest_plugins = ["_app"]

from zephyr.app import measure
from zephyr.config import ClipList, load

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")

RUN = "runs/swept/fold/seed-1"
STEMS = ("video_face_1_part_1", "video_face_2_part_1")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny trained run with an onset threshold and a quality-control reference."""
    from zephyr import run
    from zephyr.preprocess import main as preprocess

    root = tmp_path_factory.mktemp("trained")
    clips = make_dataset(root)
    preprocess([str(clips), "--cache", str(root / "cache"), "--workers", "1"])
    experiment = write_experiment(root, clips, name="swept")
    experiment.write_text(
        experiment.read_text() + "head_thresholds = [0.05, 0.3, 0.6]\n"
    )
    run.main([str(experiment)])
    return root


def checkpoint(trained) -> str:
    return (trained / RUN / "best.pt").as_posix()


def videos(trained, folder, *, timestamps: bool = True):
    """A folder holding copies of two of the run's videos (and their timestamps)."""
    folder.mkdir(parents=True)
    for stem in STEMS:
        names = [f"{stem}.mp4"] + ([f"{stem}.parquet"] if timestamps else [])
        for name in names:
            shutil.copy(trained / "data" / name, folder / name)
    return folder


def finished(client, response, timeout: float = 600):
    assert response.status_code == 200, response.text
    job = response.json()["job"]
    record = client.zephyr.jobs.wait(job["id"], timeout)
    assert record.state == "done", "\n".join(record.lines[-40:])
    return record


def make_set(client, trained, folder, name="mice", **extra):
    body = {
        "name": name,
        "folder": folder.as_posix(),
        "checkpoint": checkpoint(trained),
    }
    return finished(client, client.post("/api/measure/sets", json=body | extra))


def png(response) -> np.ndarray:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), -1)
    assert image is not None
    return image


def test_the_constants_match_the_modules_that_import_torch():
    from zephyr.app.quality import GOOD_F1
    from zephyr.predict import SETTINGS
    from zephyr.quality_control.report import REPORT

    assert (measure.SETTINGS, measure.QC_SUFFIX) == (SETTINGS, REPORT)
    assert measure.GOOD_F1 == GOOD_F1
    from zephyr.quality_control.report import REFERENCE

    assert measure.QC_REFERENCE == REFERENCE


def test_keys_are_url_safe_and_round_trip():
    recording = "C:/data/mice 1/session#video_face_1:part"
    key = measure.key_of(recording)
    assert key.isascii() and not set(key) & set("/#:=+")
    assert measure.recording_of(key) == recording


def test_importing_measure_does_not_import_qt_or_torch():
    import subprocess
    import sys

    code = (
        "import sys, zephyr.app.server, zephyr.app.measure\n"
        "bad = [m for m in ('PySide6', 'pyqtgraph', 'torch') if m in sys.modules]\n"
        "print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


def test_preview_lists_videos_and_whether_each_has_timestamps(
    client, trained, tmp_path
):
    folder = videos(trained, tmp_path / "videos")
    (folder / f"{STEMS[1]}.parquet").unlink()
    response = client.post("/api/measure/preview", json={"folder": folder.as_posix()})
    assert response.status_code == 200, response.text
    found = response.json()["videos"]
    assert [v["name"] for v in found] == [f"{s}.mp4" for s in STEMS]
    assert [v["has_timestamps"] for v in found] == [True, False]
    assert found[0]["path"] == (folder / f"{STEMS[0]}.mp4").resolve().as_posix()
    none = {"folder": folder.as_posix(), "glob": "*.avi"}
    assert client.post("/api/measure/preview", json=none).json() == {"videos": []}
    for bad in (
        {"folder": "videos"},
        {"folder": f"{folder.as_posix()}/../videos"},
        {"folder": folder.as_posix(), "glob": "../*.mp4"},
    ):
        assert client.post("/api/measure/preview", json=bad).status_code == 400, bad
    malformed = client.post("/api/measure/preview", json={})
    assert malformed.status_code == 400
    assert "folder" in malformed.json()["detail"]  # a string, as every error's


def test_measure_needs_an_open_project(tmp_path):
    from _app import make_client

    with make_client(tmp_path, None) as bare:
        response = bare.get("/api/measure/sets/mice")
        assert (response.status_code, response.json()["reason"]) == (400, "no_project")


def test_a_set_name_is_plain(client, trained, tmp_path):
    folder = videos(trained, tmp_path / "videos")
    body = {"folder": folder.as_posix(), "checkpoint": checkpoint(trained)}
    for name in ("../x", "..", ".", "a/b", "", "x" * 65, "a b", "..x", "x.", "con"):
        response = client.post("/api/measure/sets", json=body | {"name": name})
        assert response.status_code == 400, name
    assert client.get("/api/measure/sets/..x").status_code == 400
    assert client.get("/api/measure/sets/x..y").status_code == 404  # plain, absent
    assert client.zephyr.jobs.all() == []


def test_videos_without_timestamps_need_a_frame_rate(client, trained, tmp_path):
    folder = videos(trained, tmp_path / "bare", timestamps=False)
    body = {
        "name": "bare",
        "folder": folder.as_posix(),
        "checkpoint": checkpoint(trained),
    }
    response = client.post("/api/measure/sets", json=body)
    assert response.status_code == 400
    assert all(stem in response.json()["detail"] for stem in STEMS)
    assert response.json()["videos"] == [f"{s}.mp4" for s in STEMS]
    assert client.zephyr.jobs.all() == []  # nothing guessed, nothing started
    bad = client.post("/api/measure/sets", json=body | {"frame_rate": 0})
    assert bad.status_code == 400
    record = make_set(client, trained, folder, "bare", frame_rate=60)
    assert record.label == "Reading the videos of bare"
    found = client.get("/api/measure/sets/bare").json()
    assert found["name"] == "bare"
    assert found["checkpoint"] == checkpoint(trained)
    assert (found["frame"], found["box_size"]) == ([64, 48], 32)
    assert [v["stem"] for v in found["videos"]] == list(STEMS)
    for row in found["videos"]:
        assert (row["placed"], row["by"], row["score"], row["box"]) == (
            False,
            None,
            None,
            None,
        )
        assert (row["predicted"], row["has_qc"]) == (False, False)
    listed = load(
        ClipList, client.zephyr.project.predictions_dir / "bare" / "videos.toml"
    )
    assert {c.frame_rate for c in listed.resolve()} == {60.0}
    again = client.post("/api/measure/sets", json=body | {"frame_rate": 60})
    assert (again.status_code, again.json()["reason"]) == (409, "set_exists")
    unplaced = client.post("/api/measure/sets/bare/predict", json={})
    assert unplaced.status_code == 400
    assert STEMS[0] in unplaced.json()["detail"]


def test_the_measure_path_end_to_end(client, trained, tmp_path):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder)
    project = client.zephyr.project
    out = project.predictions_dir / "mice"
    found = client.get("/api/measure/sets/mice").json()
    first, second = found["videos"]

    frame = png(client.get(f"/api/measure/sets/mice/frames/{first['key']}.png"))
    assert frame.shape[:2] == (48, 64)
    assert client.get("/api/measure/sets/mice/frames/bm9wZQ.png").status_code == 404
    assert client.get("/api/measure/sets/mice/frames/!!.png").status_code == 404

    placed = client.put(
        f"/api/measure/sets/mice/boxes/{first['key']}", json={"cx": 32, "cy": 24}
    )
    assert placed.status_code == 200, placed.text
    assert placed.json() | {"box": None} == first | {
        "placed": True,
        "by": "user",
        "box": None,
    }
    assert placed.json()["box"] == [16, 8, 32, 32]
    row = client.get("/api/measure/sets/mice").json()["videos"][0]
    assert (row["placed"], row["by"], row["box"]) == (True, "user", [16, 8, 32, 32])
    on_disk = {
        c.video.stem: c.box for c in load(ClipList, out / "videos.toml").resolve()
    }
    assert on_disk == {STEMS[0]: (16, 8, 32, 32), STEMS[1]: None}

    for absent in ("quality", f"videos/{STEMS[0]}/trace", f"videos/{STEMS[0]}/crop"):
        assert client.get(f"/api/measure/sets/mice/{absent}").status_code == 404

    auto = client.post("/api/measure/sets/mice/boxes/auto")
    assert auto.status_code == 200, auto.text
    rows = auto.json()["videos"]
    assert [r["by"] for r in rows] == ["user", "auto"]
    assert 0.5 <= rows[1]["score"] <= 1.0
    assert rows[1]["box"] is not None
    crops = json.loads((out / "crops.json").read_text())
    assert crops["checkpoint"] == checkpoint(trained)
    assert set(crops["crops"]) == {measure.recording_of(second["key"])}
    listed = out / "videos.toml"
    listed.write_text(listed.read_text())  # changed on disk: the server reads it again
    rows = client.get("/api/measure/sets/mice").json()["videos"]
    assert [r["by"] for r in rows] == ["user", "auto"]

    (out / f"other{measure.PREDICTION_SUFFIX}").write_bytes(b"")  # not in the list
    response = client.post("/api/measure/sets/mice/predict", json={})
    assert (response.status_code, response.json()["reason"]) == (409, "cache_space")
    (out / f"{STEMS[0]}{measure.PREDICTION_SUFFIX}").write_bytes(b"")
    response = client.post("/api/measure/sets/mice/predict", json={})
    assert (response.status_code, response.json()["reason"]) == (
        409,
        "predictions_exist",
    )
    assert response.json()["count"] == 1
    response = client.post("/api/measure/sets/mice/predict", json={"restart": True})
    assert (response.status_code, response.json()["reason"]) == (409, "cache_space")
    assert response.json()["need_bytes"] > 0 and response.json()["free_bytes"] > 0
    assert client.zephyr.jobs.all()[0].label == "Reading the videos of mice"
    record = finished(
        client,
        client.post(
            "/api/measure/sets/mice/predict",
            json={"restart": True, "confirm_cache": True},
        ),
    )
    assert record.label == "Predicting breathing in mice"
    assert "--restart" in record.to_json()["command_line"]
    rows = client.get("/api/measure/sets/mice").json()["videos"]
    assert [(r["predicted"], r["has_qc"]) for r in rows] == [(True, True)] * 2
    assert not (out / f"other{measure.PREDICTION_SUFFIX}").exists()

    trace = client.get(f"/api/measure/sets/mice/videos/{STEMS[0]}/trace?px=50").json()
    assert 19 < trace["duration"] <= 20 and trace["origin"] >= 100
    for series in ("t", "lo", "hi", "onset"):
        assert 0 < len(trace[series]) <= 100, series
    assert 0 <= trace["t"][0] <= trace["duration"] / 50
    assert all(0 <= t <= trace["duration"] for t in trace["inhales"])
    assert trace["threshold"] in (0.05, 0.3, 0.6)
    from zephyr.signal import trace_events  # the tiny network's trace is near flat

    table = pd.read_parquet(out / f"{STEMS[0]}{measure.PREDICTION_SUFFIX}")
    peaks, troughs = trace_events(table["time"].to_numpy(), table["signal"].to_numpy())
    assert (len(trace["peaks"]), len(trace["troughs"])) == (len(peaks), len(troughs))
    rate = trace["rate"]
    assert len(rate["start"]) == len(rate["end"]) == len(rate["hz"]) <= 50
    assert all(0 <= t <= trace["duration"] for t in trace["peaks"] + trace["troughs"])
    span = client.get(
        f"/api/measure/sets/mice/videos/{STEMS[0]}/trace?t0=5&t1=6&px=1200"
    ).json()
    assert all(5 <= t <= 6 for t in span["t"]) and len(span["t"]) in (60, 61)
    assert span["lo"] == span["hi"]  # fewer samples than buckets: the samples
    assert all(5 <= t <= 6 for t in span["inhales"])

    crop = png(client.get(f"/api/measure/sets/mice/videos/{STEMS[0]}/crop?t=2.5"))
    assert crop.shape == (32, 32)
    assert client.get("/api/measure/sets/mice/videos/nope/crop?t=0").status_code == 404

    quality = client.get("/api/measure/sets/mice/quality").json()
    assert quality["has_reference"] is True
    assert quality["good_f1"] == measure.GOOD_F1
    names = [m["name"] for m in quality["measures"]]
    assert names[0] == "head_trace_f1" and set(quality["rows"]) == set(names)
    assert quality["measures"][0]["better"] == "higher"
    videos_rows = [r for r in quality["rows"][names[0]] if r["kind"] == "video"]
    assert [r["stem"] for r in videos_rows] == list(STEMS)
    assert all(r["n"] >= 0 for r in videos_rows)
    split = client.get("/api/measure/sets/mice/quality?good_f1=0.5").json()
    assert split["good_f1"] == 0.5

    windows = client.get(
        f"/api/measure/sets/mice/videos/{STEMS[0]}/windows?measure=peak_prob"
    ).json()
    assert windows["windows"]
    assert windows["windows"][0]["start"] == pytest.approx(0, abs=1.0)
    for window in windows["windows"]:
        if windows["good_range"] is None or window["value"] is None:
            assert window["outside"] is False
        else:
            # peak_prob scores higher when better: only a value below the range counts.
            assert window["outside"] == (window["value"] < windows["good_range"][0])
    wrong = f"/api/measure/sets/mice/videos/{STEMS[0]}/windows?measure=nope"
    assert client.get(wrong).status_code == 400

    # The list's counts come in one request, the same as each video's windows say.
    outside = client.get("/api/measure/sets/mice/outside?measure=peak_prob").json()
    assert outside["good_range"] == windows["good_range"]
    assert set(outside["counts"]) == set(STEMS)
    assert outside["counts"][STEMS[0]] == sum(w["outside"] for w in windows["windows"])
    assert client.get("/api/measure/sets/mice/outside?measure=nope").status_code == 400

    (out / f"other{measure.PREDICTION_SUFFIX}").write_bytes(b"")  # not in the list
    (out / f"other{measure.QC_SUFFIX}").write_text("{}")
    exported = client.get("/api/measure/sets/mice/export.zip")
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "application/zip"
    names = sorted(zipfile.ZipFile(io.BytesIO(exported.content)).namelist())
    assert names == sorted(
        [f"{s}{measure.PREDICTION_SUFFIX}" for s in STEMS]
        + [f"{s}{measure.QC_SUFFIX}" for s in STEMS]
    )

    again = client.post("/api/measure/sets/mice/predict", json={})
    assert (again.status_code, again.json()["reason"]) == (409, "predictions_exist")

    removed = client.delete(f"/api/measure/sets/mice/boxes/{second['key']}")
    assert removed.status_code == 200
    assert (removed.json()["placed"], removed.json()["by"]) == (False, None)
    on_disk = {
        c.video.stem: c.box for c in load(ClipList, out / "videos.toml").resolve()
    }
    assert on_disk[STEMS[1]] is None
    assert json.loads((out / "crops.json").read_text())["crops"] == {}

    # A video taken out keeps its report in the folder; it is no longer the set's.
    (out / f"other{measure.QC_SUFFIX}").unlink()  # not a report: QualityState fails
    taken = client.post(
        "/api/measure/sets/mice/videos/remove", json={"keys": [second["key"]]}
    )
    assert taken.status_code == 200, taken.text
    assert (out / f"{STEMS[1]}{measure.QC_SUFFIX}").exists()
    quality = client.get("/api/measure/sets/mice/quality")
    assert quality.status_code == 200, quality.text
    quality = quality.json()
    rows = quality["rows"][quality["measures"][0]["name"]]
    assert [r["stem"] for r in rows if r["kind"] == "video"] == [STEMS[0]]
    outside = client.get("/api/measure/sets/mice/outside?measure=peak_prob").json()
    assert set(outside["counts"]) == {STEMS[0]}

    logged = client.zephyr.log.since(0)[0]
    texts = [e["text"] for e in logged]
    assert "Made the set mice: 2 video(s), 2 with timestamps" in texts
    assert f"Placed the crop of {STEMS[0]}.mp4 in mice at [16, 8, 32, 32]" in texts
    assert any(
        t.startswith("Auto placed 1 crop(s) in mice; lowest match 0.") for t in texts
    )
    assert any("confirmed predict all again and the cache space" in t for t in texts)
    assert f"Removed the crop of {STEMS[1]}.mp4 in mice" in texts
    assert "Queued: Predicting breathing in mice" in texts
    assert any(
        t.startswith("Finished: Predicting breathing in mice in ") for t in texts
    )
    commands = [e for e in logged if e["source"] == "command"]
    assert [e["text"].split()[1] for e in commands] == ["clips", "annotate", "predict"]
    assert any(e["source"] == "output" and e["job"] == record.id for e in logged)


def test_the_advanced_settings_reach_the_predict_command_only_when_set(
    client, trained, tmp_path, monkeypatch
):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder)
    for row in client.get("/api/measure/sets/mice").json()["videos"]:
        url = f"/api/measure/sets/mice/boxes/{row['key']}"
        assert client.put(url, json={"cx": 32, "cy": 24}).status_code == 200
    given = []

    class Record:  # what the route answers with; the command is not run
        def to_json(self):
            return {"id": "j", "state": "queued"}

    def submit(jobs, label):
        given.append(jobs[0].argv)
        return Record()

    monkeypatch.setattr(client.zephyr.jobs, "submit", submit)
    url = "/api/measure/sets/mice/predict"

    def argv(**extra):
        response = client.post(url, json={"keep_frames": False} | extra)
        assert response.status_code == 200, response.text
        return given.pop()

    today = argv()
    assert "--head-threshold" not in today and "--device" not in today
    # The run's reference is calibrated at 0.6: quality control needs that one.
    refused = client.post(url, json={"keep_frames": False, "head_threshold": 0.4})
    assert (refused.status_code, refused.json()["reason"]) == (
        400,
        "threshold_not_calibrated",
    )
    assert refused.json()["calibrated_at"] == 0.6 and not given
    tuned = argv(head_threshold=0.4, device="cpu", quality=False)
    plain = argv(quality=False)
    assert tuned[: len(plain)] == plain
    assert tuned[len(plain) :] == ["--head-threshold", "0.4", "--device", "cpu"]
    assert argv(head_threshold=0.6)[len(today) :] == ["--head-threshold", "0.6"]
    assert argv(device="cuda:1")[len(today) :] == ["--device", "cuda:1"]
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert any("onset threshold 0.4, device cpu" in t for t in texts)


def test_videos_have_settings_of_their_own_and_go_out_together(
    client, trained, tmp_path
):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder)
    out = client.zephyr.project.predictions_dir / "mice"
    first, second = client.get("/api/measure/sets/mice").json()["videos"]
    assert (first["timestamps"], first["frame_rate"], first["frame"]) == (
        True,
        None,
        None,
    )
    assert first["input_scale"] == 1.0
    assert 19 < first["duration"] <= 21  # from the timestamps file's footer
    place = f"/api/measure/sets/mice/boxes/{first['key']}"
    assert client.put(place, json={"cx": 32, "cy": 24}).status_code == 200
    url = "/api/measure/sets/mice/videos/settings"

    scaled = client.post(url, json={"keys": [first["key"]], "input_scale": 2})
    assert scaled.status_code == 200, scaled.text
    row, other = scaled.json()["videos"]
    assert (row["input_scale"], row["frame"], row["placed"]) == (2.0, [128, 96], True)
    assert row["box"][2:] == [32, 32]  # the network's crop: the same pixels
    assert scaled.json()["frame"] == [64, 48] and scaled.json()["box_size"] == 32
    assert (other["frame"], other["placed"]) == (None, False)
    frame = png(client.get(f"/api/measure/sets/mice/frames/{first['key']}.png"))
    assert frame.shape[:2] == (96, 128)  # the video on its own frame
    listed = {c.video.stem: c for c in load(ClipList, out / "videos.toml").resolve()}
    assert listed[STEMS[0]].frame == (128, 96)

    rated = client.post(url, json={"keys": [second["key"]], "frame_rate": 60})
    assert rated.status_code == 200, rated.text
    row = rated.json()["videos"][1]
    assert (row["frame_rate"], row["timestamps"]) == (60.0, None)
    back = client.post(url, json={"keys": [second["key"]], "frame_rate": None})
    assert back.json()["videos"][1]["timestamps"] is True
    assert back.json()["videos"][1]["frame_rate"] is None
    # Read from disk again (the rate went through the list): a crop placed on a
    # frame of its own is still placed, one left at its default still is not.
    assert client.post(
        url, json={"keys": [second["key"]], "input_scale": 1.5}
    ).is_success
    listed_at = (out / "videos.toml").stat()
    os.utime(
        out / "videos.toml", ns=(listed_at.st_atime_ns, listed_at.st_mtime_ns + 10**9)
    )
    again = client.get("/api/measure/sets/mice").json()["videos"]
    assert [(v["placed"], v["input_scale"]) for v in again] == [
        (True, 2.0),
        (False, 1.5),
    ]
    unplaced = client.post("/api/measure/sets/mice/predict", json={})
    assert unplaced.json()["videos"] == [f"{STEMS[1]}.mp4"]
    both = [first["key"], second["key"]]
    for bad in (
        {"keys": both, "input_scale": 0.01},
        {"keys": both, "input_scale": None},
        {"keys": both, "frame_rate": 0},
        {"keys": both},
        {"keys": [], "input_scale": 1},
    ):
        assert client.post(url, json=bad).status_code == 400, bad

    (out / f"{STEMS[1]}{measure.PREDICTION_SUFFIX}").write_bytes(b"")
    before = (out / "videos.toml").read_bytes()
    url = "/api/measure/sets/mice/videos/remove"
    every = client.post(url, json={"keys": both})  # a list keeps one clip at least
    assert every.status_code == 400 and "the list is unchanged" in every.text
    assert (out / "videos.toml").read_bytes() == before
    removed = client.post(url, json={"keys": [second["key"], second["key"]]})
    assert removed.status_code == 200, removed.text
    assert [v["stem"] for v in removed.json()["videos"]] == [STEMS[0]]
    assert (out / f"{STEMS[1]}{measure.PREDICTION_SUFFIX}").exists()
    assert all((folder / f"{s}.mp4").exists() for s in STEMS)  # never the videos
    gone = client.post(url, json={"keys": both})
    assert gone.status_code == 404
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert any("out of mice (the files are kept)" in t for t in texts)


def test_set_names_start_and_end_plainly_and_are_no_windows_device():
    for good in ("a", "mice", "Mice_2.b-c", "x" * 64, "console", "com10"):
        assert measure.set_name(good) == good
    for bad in (
        "-x",
        "x-",
        ".x",
        "x.",
        "_x",
        "con",
        "CON",
        "nul.txt",
        "Com1",
        "lpt9.a",
    ):
        with pytest.raises(measure.ApiError):
            measure.set_name(bad)


def test_a_list_name_is_no_windows_device_either():
    from zephyr.app.lists import list_name

    assert list_name("console") == "console"
    for bad in ("con", "NUL", "com1.toml", "Lpt9"):
        with pytest.raises(measure.ApiError):
            list_name(bad)


def test_a_stem_is_a_plain_file_name():
    assert measure.checked_stem("video_face_1_part_1") == "video_face_1_part_1"
    for bad in ("", ".", "..", "a/b", "a\\b", "C:x", "a:b", "a\0b"):
        with pytest.raises(measure.ApiError):
            measure.checked_stem(bad)


def test_beyond_counts_only_the_worse_side():
    good = (0.4, 0.8)
    assert measure.beyond(0.3, good, "higher") and not measure.beyond(
        0.9, good, "higher"
    )
    assert measure.beyond(0.9, good, "lower") and not measure.beyond(0.3, good, "lower")
    assert not measure.beyond(0.3, good, None) and not measure.beyond(0.9, good, None)
    assert not measure.beyond(None, good, "higher")
    assert not measure.beyond(0.3, None, "higher")


def test_videos_are_added_to_a_set_and_taken_out_of_it(client, trained, tmp_path):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder, glob=f"{STEMS[0]}.mp4")
    out = client.zephyr.project.predictions_dir / "mice"
    more = tmp_path / "more"
    more.mkdir()
    bare = more / f"{STEMS[1]}.mp4"
    shutil.copy(trained / "data" / bare.name, bare)  # no timestamps beside it
    url = "/api/measure/sets/mice/videos"
    jobs = len(client.zephyr.jobs.all())
    refused = client.post(url, json={"paths": [bare.as_posix()]})
    assert (refused.status_code, refused.json()["reason"]) == (400, "no_timestamps")
    assert refused.json()["videos"] == [bare.name] and bare.name in refused.text
    for wrong in (["relative.mp4"], [(more / "gone.mp4").as_posix()], []):
        assert client.post(url, json={"paths": wrong}).status_code in (400, 404)
    assert len(client.zephyr.jobs.all()) == jobs  # nothing guessed, nothing started

    added = client.post(url, json={"paths": [bare.as_posix()], "frame_rate": 60})
    record = finished(client, added)
    assert record.to_json()["command"] == "annotate"
    found = client.get("/api/measure/sets/mice").json()
    assert [v["stem"] for v in found["videos"]] == list(STEMS)
    new = found["videos"][1]
    assert (new["placed"], new["video"]) == (False, bare.resolve().as_posix())
    png(client.get(f"/api/measure/sets/mice/frames/{new['key']}.png"))  # cached
    rates = {
        c.video.stem: c.frame_rate
        for c in load(ClipList, out / "videos.toml").resolve()
    }
    assert rates == {STEMS[0]: None, STEMS[1]: 60.0}
    again = client.post(url, json={"paths": [bare.as_posix()], "frame_rate": 60})
    assert again.status_code == 400  # in the set already

    kept = out / f"{STEMS[1]}{measure.PREDICTION_SUFFIX}"
    kept.write_bytes(b"")
    removed = client.delete(f"/api/measure/sets/mice/videos/{new['key']}")
    assert removed.status_code == 200, removed.text
    assert [v["stem"] for v in removed.json()["videos"]] == [STEMS[0]]
    listed = load(ClipList, out / "videos.toml").resolve()
    assert [c.video.stem for c in listed] == [STEMS[0]]
    assert kept.exists()  # its prediction is kept
    assert (
        client.delete(f"/api/measure/sets/mice/videos/{new['key']}").status_code == 404
    )
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert f"Added 1 video(s) to mice: {bare.name}" in texts
    assert f"Took {bare.name} out of mice (the files are kept)" in texts


def test_a_set_predicted_by_another_network_is_never_replaced(
    client, trained, tmp_path
):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder)
    out = client.zephyr.project.predictions_dir / "mice"
    best = trained / RUN / "best.pt"
    record = {
        "checkpoint": best.as_posix(),
        "checkpoint_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
    }
    (out / measure.SETTINGS).write_text(json.dumps(record))
    kept = out / f"{STEMS[0]}{measure.PREDICTION_SUFFIX}"
    kept.write_bytes(b"")
    other = tmp_path / "other.pt"
    other.write_bytes(b"another network")
    body = {
        "name": "mice",
        "folder": folder.as_posix(),
        "checkpoint": other.as_posix(),
        "replace": True,
    }
    crops = (out / measure.CROPS).read_text()
    jobs = len(client.zephyr.jobs.all())
    refused = client.post("/api/measure/sets", json=body)
    assert refused.status_code == 409, refused.text
    assert refused.json()["reason"] == "other_checkpoint"
    assert refused.json()["checkpoint"] == best.as_posix()
    assert len(client.zephyr.jobs.all()) == jobs  # nothing started
    assert kept.exists() and json.loads((out / measure.SETTINGS).read_text()) == record
    assert (out / measure.CROPS).read_text() == crops  # nothing written
    same = tmp_path / "same.pt"  # the same network's bytes: its predictions stay good
    shutil.copy(best, same)
    finished(
        client,
        client.post("/api/measure/sets", json=body | {"checkpoint": same.as_posix()}),
    )


def test_an_excluded_video_is_in_the_set_to_add_and_to_take_out(
    client, trained, tmp_path
):
    import tomlkit

    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder)
    out = client.zephyr.project.predictions_dir / "mice"
    keys = [v["key"] for v in client.get("/api/measure/sets/mice").json()["videos"]]
    path = out / "videos.toml"
    doc = tomlkit.parse(path.read_text())
    doc["clip"][1]["selection"] = "exclude"
    path.write_text(tomlkit.dumps(doc))
    url = "/api/measure/sets/mice/videos"
    jobs = len(client.zephyr.jobs.all())
    again = client.post(url, json={"paths": [(folder / f"{STEMS[1]}.mp4").as_posix()]})
    assert again.status_code == 400 and "already" in again.json()["detail"]
    assert len(client.zephyr.jobs.all()) == jobs
    removed = client.delete(f"{url}/{keys[1]}")
    assert removed.status_code == 200, removed.text
    listed = load(ClipList, path).resolve(include_excluded=True)
    assert [c.video.stem for c in listed] == [STEMS[0]]


def test_only_videos_without_timestamps_are_given_the_frame_rate(
    client, trained, tmp_path
):
    folder = videos(trained, tmp_path / "videos")
    make_set(client, trained, folder, glob=f"{STEMS[0]}.mp4")
    bare = tmp_path / "bare" / "video_face_3_part_1.mp4"
    bare.parent.mkdir()
    shutil.copy(trained / "data" / bare.name, bare)  # no timestamps beside it
    stamped = folder / f"{STEMS[1]}.mp4"
    paths = [stamped.as_posix(), bare.as_posix()]
    finished(
        client,
        client.post(
            "/api/measure/sets/mice/videos", json={"paths": paths, "frame_rate": 60}
        ),
    )
    out = client.zephyr.project.predictions_dir / "mice"
    rates = {
        c.video.stem: c.frame_rate
        for c in load(ClipList, out / "videos.toml").resolve()
    }
    assert rates == {STEMS[0]: None, STEMS[1]: None, bare.stem: 60.0}

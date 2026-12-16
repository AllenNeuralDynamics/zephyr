"""The served app's knobs that need no trained network: the timestamps pattern of a new
set, editing a set's clip list as text and checking its files, and the bounds of the
predict request's advanced fields."""

import re

import pytest

pytest_plugins = ["_app"]

from zephyr.app import measure
from zephyr.config import ClipList, load

LIST = """\
# Clip list written by `zephyr clips scan`.
# For predicting with {checkpoint}.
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


class Submitted:
    """What ``JobManager.submit`` was given, in place of running it."""

    def __init__(self) -> None:
        self.calls: list[tuple[list, str]] = []

    def __call__(self, jobs, label):
        self.calls.append((jobs, label))
        outer = self

        class Record:
            def to_json(self):
                return {
                    "id": f"j{len(outer.calls)}",
                    "command": jobs[0].command,
                    "command_line": " && ".join(j.command_line() for j in jobs),
                    "label": label,
                    "state": "queued",
                    "progress": None,
                    "returncode": None,
                }

        return Record()


@pytest.fixture
def submitted(client, monkeypatch):
    found = Submitted()
    monkeypatch.setattr(client.zephyr.jobs, "submit", found)
    return found


def make_list(client, tmp_path, name="mice"):
    folder = tmp_path / "videos"
    folder.mkdir(exist_ok=True)
    out = client.zephyr.project.predictions_dir / name
    out.mkdir(parents=True)
    path = out / "videos.toml"
    text = LIST.format(folder=folder.as_posix(), checkpoint="best.pt")
    path.write_bytes(text.encode("utf-8"))
    return path


# ---- 1. the timestamps pattern ---------------------------------------------------------


def test_the_timestamps_pattern_reaches_the_preview_and_clips_scan(
    client, submitted, tmp_path
):
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("a.mp4", "b.mp4", "a_times.parquet", "b.parquet"):
        (folder / name).write_bytes(b"")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"")
    preview = {"folder": folder.as_posix()}

    def found(**extra):
        response = client.post("/api/measure/preview", json=preview | extra)
        assert response.status_code == 200, response.text
        return [v["has_timestamps"] for v in response.json()["videos"]]

    assert found() == [False, True]  # the default, {stem}.parquet: b's only
    assert found(timestamps="{stem}_times.parquet") == [True, False]
    assert found(timestamps="{group}_times.parquet") == [True, False]
    for bad in ("../{stem}.parquet", "/abs/{stem}.parquet", "C:/x.parquet", "", "-x"):
        response = client.post(
            "/api/measure/preview", json=preview | {"timestamps": bad}
        )
        assert response.status_code == 400, bad
    unknown = client.post(
        "/api/measure/preview", json=preview | {"timestamps": "{session}.parquet"}
    )
    assert unknown.status_code == 400 and "session" in unknown.json()["detail"]

    body = preview | {"name": "mice", "checkpoint": checkpoint.as_posix()}
    lacking = client.post(
        "/api/measure/sets", json=body | {"timestamps": "{stem}_times.parquet"}
    )
    assert (lacking.status_code, lacking.json()["reason"]) == (400, "no_timestamps")
    assert lacking.json()["videos"] == ["b.mp4"]
    assert "<name>_times.parquet" in lacking.json()["detail"]
    assert submitted.calls == []

    (folder / "b_times.parquet").write_bytes(b"")
    made = client.post(
        "/api/measure/sets", json=body | {"timestamps": "{stem}_times.parquet"}
    )
    assert made.status_code == 200, made.text
    scan = submitted.calls[-1][0][0]
    assert scan.command == "clips"
    assert scan.argv[scan.argv.index("--timestamps") + 1] == "{stem}_times.parquet"
    assert "--frame-rate" not in scan.argv

    # The default is today's command line; a frame rate stands in for timestamps.
    (folder / "a.parquet").write_bytes(b"")
    default = client.post("/api/measure/sets", json=body | {"replace": True})
    assert default.status_code == 200, default.text
    assert "--timestamps" not in submitted.calls[-1][0][0].argv
    client.post(
        "/api/measure/sets",
        json=body
        | {"replace": True, "timestamps": "{stem}_nope.parquet", "frame_rate": 60},
    )
    argv = submitted.calls[-1][0][0].argv
    assert "--frame-rate" in argv and "--timestamps" not in argv


# ---- 2. the clip list as text ----------------------------------------------------------


def test_the_list_reads_back_as_text_with_its_version(client, tmp_path):
    path = make_list(client, tmp_path)
    response = client.get("/api/measure/sets/mice/list")
    assert response.status_code == 200, response.text
    got = response.json()
    assert got["text"] == path.read_bytes().decode("utf-8")
    assert got["version"] == measure.list_version(path.read_bytes())
    assert client.get("/api/measure/sets/nope/list").status_code == 404
    assert client.get("/api/measure/sets/..x/list").status_code == 400


def test_an_invalid_list_is_refused_with_the_loaders_message(client, tmp_path):
    path = make_list(client, tmp_path)
    before = path.read_bytes()
    version = measure.list_version(before)
    url = "/api/measure/sets/mice/list"
    for text, says in (
        ("[preprocess\ntarget_size = [64, 48]\n", "predictions/mice/videos.toml"),
        (
            path.read_text().replace("target_size = [64, 48]", "target_size = 3"),
            "target_size",
        ),
        (path.read_text().replace('video = "', 'vidoe = "', 1), "vidoe"),
    ):
        response = client.put(url, json={"text": text, "version": version})
        assert response.status_code == 400, text
        assert response.json()["reason"] == "invalid_list"
        assert says in response.json()["detail"]
        assert ".part" not in response.json()["detail"]
        assert path.read_bytes() == before  # unchanged
    load(ClipList, path, check_files=False)  # and still loads
    assert not path.with_name("videos.toml.part").exists()


def test_a_toml_error_names_its_line_as_the_editor_reads_it(client, tmp_path):
    # The editor marks the line of "(at line N, column M)"; a field error names none.
    path = make_list(client, tmp_path)
    version = measure.list_version(path.read_bytes())
    url = "/api/measure/sets/mice/list"
    text = path.read_text().replace("[derive]", "[derive")
    bad = client.put(url, json={"text": text, "version": version}).json()["detail"]
    line = text.splitlines().index("[derive") + 1
    assert re.search(rf"\(at line {line}, column \d+\)", bad), bad
    text = path.read_text().replace("target_size = [64, 48]", "target_size = 3")
    field = client.put(url, json={"text": text, "version": version}).json()["detail"]
    assert "at line" not in field, field


def test_a_valid_list_is_saved_and_a_changed_file_is_not_overwritten(
    client, submitted, tmp_path
):
    path = make_list(client, tmp_path)
    url = "/api/measure/sets/mice/list"
    read = client.get(url).json()
    text = read["text"].replace('video = "', 'box = [1, 2, 32, 32]\nvideo = "', 1)
    saved = client.put(url, json={"text": text, "version": read["version"]})
    assert saved.status_code == 200, saved.text
    assert path.read_bytes().decode("utf-8") == text
    assert saved.json()["version"] == measure.list_version(path.read_bytes())
    assert saved.json()["outdated"] == []  # nothing predicted yet
    boxes = [c.box for c in client.zephyr.project.load_list(path).resolve()]
    assert boxes == [(1, 2, 32, 32), None]
    # No frame of either video is cached: they are read, as added videos are.
    assert saved.json()["job"]["command"] == "annotate"
    assert "--prepare" in submitted.calls[-1][0][0].argv

    # The file changes on disk after it was read: a save is refused, then forced.
    stale = saved.json()["version"]
    path.write_bytes((text + "\n# edited elsewhere\n").encode("utf-8"))
    again = client.put(url, json={"text": text, "version": stale})
    assert (again.status_code, again.json()["reason"]) == (409, "list_changed")
    assert again.json()["version"] == measure.list_version(path.read_bytes())
    assert path.read_bytes().decode("utf-8").endswith("# edited elsewhere\n")
    forced = client.put(url, json={"text": text, "version": stale, "overwrite": True})
    assert forced.status_code == 200, forced.text
    assert path.read_bytes().decode("utf-8") == text
    texts = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert any(t.startswith("Saved predictions/mice/videos.toml") for t in texts)
    assert any("over a change on disk" in t for t in texts)


def test_a_predicted_video_whose_clip_changed_is_named_and_its_files_kept(
    client, submitted, tmp_path
):
    path = make_list(client, tmp_path)
    out = path.parent
    kept = out / f"a{measure.PREDICTION_SUFFIX}"
    kept.write_bytes(b"")
    (out / f"b{measure.PREDICTION_SUFFIX}").write_bytes(b"")
    url = "/api/measure/sets/mice/list"
    read = client.get(url).json()
    text = read["text"].replace('video = "', 'box = [4, 4, 32, 32]\nvideo = "', 1)
    saved = client.put(url, json={"text": text, "version": read["version"]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["outdated"] == ["a"]  # b's clip is the same
    assert kept.exists()  # nothing is re-predicted or deleted
    resized = saved.json()["text"].replace("[64, 48]", "[128, 96]")
    again = client.put(url, json={"text": resized, "version": saved.json()["version"]})
    assert again.json()["outdated"] == ["a", "b"]  # another [preprocess]


def test_check_files_runs_clips_check_as_a_job(client, tmp_path):
    path = make_list(client, tmp_path)
    response = client.post("/api/measure/sets/mice/check")
    assert response.status_code == 200, response.text
    job = response.json()["job"]
    assert job["label"] == "Checking the files of mice"
    assert job["command_line"].split()[:3] == ["zephyr", "clips", "check"]
    record = client.zephyr.jobs.wait(job["id"], 120)
    assert record.state == "failed"  # the videos do not exist: it says so
    assert any("BAD" in line for line in record.lines), record.lines[-20:]
    assert path.exists()
    assert client.post("/api/measure/sets/nope/check").status_code == 404


def test_the_list_routes_need_the_token(client, tmp_path):
    make_list(client, tmp_path)
    for method, url in (
        ("get", "/api/measure/sets/mice/list"),
        ("put", "/api/measure/sets/mice/list"),
        ("post", "/api/measure/sets/mice/check"),
    ):
        response = getattr(client, method)(url, headers={"Authorization": "Bearer no"})
        assert response.status_code == 401, url


# ---- 3. the advanced fields' bounds ----------------------------------------------------


def test_the_advanced_predict_fields_are_bounded(client, submitted, tmp_path):
    make_list(client, tmp_path)
    url = "/api/measure/sets/mice/predict"
    for bad in (
        {"head_threshold": 0},
        {"head_threshold": 1},
        {"head_threshold": -0.2},
        {"head_threshold": "high"},
        {"device": "gpu"},
        {"device": "cuda:x"},
        {"device": "--restart"},
    ):
        response = client.post(url, json=bad)
        assert response.status_code == 400, bad
        assert isinstance(response.json()["detail"], str)
    assert submitted.calls == []  # nothing started

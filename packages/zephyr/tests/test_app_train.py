"""The browser app's Train path on the server: clip lists made without a network and
their free crops, the split (experiments, as a form and as text), preprocessing and
training with every ask-first ``409``, runs and their results.

The label editor's routes are in ``test_app_labels.py``."""

import json
import socket
import threading
import time
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _app import make_client
from _synthetic import HAS_FFMPEG, TINY_TRAINING, make_clip

from zephyr.app.measure import key_of
from zephyr.app.project import Project
from zephyr.app.state import AppState, posix

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
GROUPS = (1, 2, 3)


def ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def asked(response, reason: str) -> dict:
    assert response.status_code == 409, response.text
    body = response.json()
    assert body["reason"] == reason, body
    return body


def finished(client, response, timeout: float = 600):
    job = ok(response)["job"]
    record = client.zephyr.jobs.wait(job["id"], timeout)
    assert record.state == "done", "\n".join(record.lines[-40:])
    return record


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    """Three sessions of one clip each: video, timestamps and a 3 Hz thermistor."""
    folder = tmp_path_factory.mktemp("videos") / "data"
    for group in GROUPS:
        make_clip(folder, group, 1)  # 20 s: a shorter clip rounds under select_fs
    return folder


@pytest.fixture
def client(tmp_path):
    project = Project.open(tmp_path / "project", create=True)
    with make_client(tmp_path, project) as c:
        yield c


def make_list(client, data: Path, name: str = "clips", boxed: bool = False, **extra):
    body = {"name": name, "folder": data.as_posix()} | extra
    record = finished(client, client.post("/api/train/lists", json=body))
    if boxed:  # an experiment needs every clip's crop: one by hand, Auto the rest
        first = ok(client.get(f"/api/train/lists/{name}/boxes"))["videos"][0]["key"]
        ok(
            client.put(
                f"/api/train/lists/{name}/boxes/{first}", json={"cx": 32, "cy": 24}
            )
        )
        ok(client.post(f"/api/train/lists/{name}/boxes/auto"))
    return record


def test_preview_and_a_new_list(client, data):
    found = ok(client.post("/api/train/preview", json={"folder": data.as_posix()}))
    assert [
        (v["group"], v["has_timestamps"], v["has_sensor"]) for v in found["videos"]
    ] == [(str(g), True, True) for g in GROUPS]
    assert found["groups"] == 3 and found["native"] == [64, 48]
    assert [f["size"] for f in found["frames"]][:2] == [[64, 48], [32, 24]]

    record = make_list(client, data, divisor=1)
    assert record.label == "Reading the videos of clips"
    assert [j.command for j in record.jobs] == ["clips", "annotate"]
    summaries = ok(client.get("/api/session"))["project"]["lists"]
    assert [(s["name"], s["clips"], s["sensed"], s["groups"]) for s in summaries] == [
        ("clips", 3, 3, 3)
    ]

    again = client.post(
        "/api/train/lists", json={"name": "clips", "folder": data.as_posix()}
    )
    asked(again, "list_exists")
    bad = client.post("/api/train/lists", json={"name": "../x", "folder": "/x"})
    assert bad.status_code == 400

    groups = ok(client.get("/api/train/lists/clips/groups"))["groups"]
    assert [(g["name"], g["clips"], g["sensed"]) for g in groups] == [
        (str(g), 1, 1) for g in GROUPS
    ]


def test_crops_are_free_on_a_list_without_a_network(client, data):
    make_list(client, data)
    path = client.zephyr.project.root / "clips.toml"
    boxes = ok(client.get("/api/train/lists/clips/boxes"))
    assert boxes["frame"] == [64, 48] and boxes["native"] == [64, 48]
    assert boxes["box_size"] == 48  # the default 128, cut to the frame
    assert boxes["missing"] == [] and boxes["total"] == 3 and boxes["placed"] == 0
    first, second, third = boxes["videos"]
    assert first["sensor"] and first["group"] == "1" and len(first["parts"]) == 1

    boxes = ok(client.post("/api/train/lists/clips/boxes/size", json={"delta": -16}))
    assert boxes["box_size"] == 32
    boxes = ok(client.post("/api/train/lists/clips/boxes/target", json={"divisor": 2}))
    assert boxes["frame"] == [32, 24] and boxes["box_size"] == 24
    boxes = ok(
        client.post("/api/train/lists/clips/boxes/target", json={"size": [64, 48]})
    )
    assert boxes["frame"] == [64, 48]
    boxes = ok(client.post("/api/train/lists/clips/boxes/size", json={"box_size": 32}))

    placed = ok(
        client.put(
            f"/api/train/lists/clips/boxes/{first['key']}", json={"cx": 32, "cy": 24}
        )
    )
    row = placed["videos"][0]
    assert (row["placed"], row["by"], row["box"]) == (True, "user", [16, 8, 32, 32])
    saved = tomllib.loads(path.read_text())
    assert saved["preprocess"]["target_size"] == [64, 48]
    assert saved["clip"][0]["box"] == [16, 8, 32, 32]

    frame = client.get(f"/api/train/lists/clips/frames/{first['key']}.png")
    assert frame.status_code == 200 and frame.headers["content-type"] == "image/png"

    boxes = ok(client.post("/api/train/lists/clips/boxes/auto"))
    assert [v["by"] for v in boxes["videos"]] == ["user", "auto", "auto"]
    # The list read again (changed on disk: an edit, videos added) keeps the marks
    # of the crops Auto placed while they are where Auto put them.
    path.write_text(path.read_text() + "\n# touched\n")
    boxes = ok(client.get("/api/train/lists/clips/boxes"))
    assert [v["by"] for v in boxes["videos"]] == ["user", "auto", "auto"]

    boxes = ok(
        client.post(
            f"/api/train/lists/clips/boxes/{third['key']}/exclude", json={"value": True}
        )
    )
    assert boxes["videos"][2]["excluded"] and boxes["total"] == 2
    assert tomllib.loads(path.read_text())["clip"][2]["selection"] == "exclude"
    boxes = ok(
        client.post(
            f"/api/train/lists/clips/boxes/{third['key']}/exclude",
            json={"value": False},
        )
    )
    assert not boxes["videos"][2]["excluded"]

    boxes = ok(client.delete(f"/api/train/lists/clips/boxes/{second['key']}"))
    assert not boxes["videos"][1]["placed"]
    boxes = ok(
        client.post(f"/api/train/lists/clips/boxes/{second['key']}/copy-previous")
    )
    assert boxes["videos"][1]["box"] == boxes["videos"][0]["box"]

    boxes = ok(
        client.post(
            "/api/train/lists/clips/videos/settings",
            json={"keys": [first["key"]], "input_scale": 2},
        )
    )
    assert boxes["videos"][0]["frame"] == [128, 96]
    assert boxes["videos"][0]["input_scale"] == 2


def test_the_list_as_text(client, data):
    make_list(client, data)
    read = ok(client.get("/api/train/lists/clips/list"))
    assert "[[clip]]" in read["text"]
    bad = client.put(
        "/api/train/lists/clips/list",
        json={"text": "[[clip]\n", "version": read["version"]},
    )
    assert (bad.status_code, bad.json()["reason"]) == (400, "invalid_list")
    edited = read["text"].replace("[[clip]]", "# a note\n[[clip]]", 1)
    saved = ok(
        client.put(
            "/api/train/lists/clips/list",
            json={"text": edited, "version": read["version"]},
        )
    )
    assert saved["job"] is None and saved["outdated"] == []
    stale = client.put(
        "/api/train/lists/clips/list", json={"text": edited, "version": read["version"]}
    )
    asked(stale, "list_changed")


def write_experiment(client, **extra) -> dict:
    body = {
        "name": "held-out",
        "list": "clips",
        "train": ["1"],
        "val": ["2"],
        "test": ["3"],
        "seeds": [1],
        "device": "cpu",
        "amp": "off",
        "num_workers": 0,
    } | extra
    return ok(client.post("/api/train/experiments", json=body))


def tiny(client, name: str = "held-out") -> None:
    """Cut the experiment's training to a few steps on CPU, through the editor."""
    read = ok(client.get(f"/api/train/experiments/{name}/text"))
    text = read["text"]
    if "[fold.train_params]" in text:  # the form wrote some (the threshold grid)
        text = text.replace("[fold.train_params]\n", TINY_TRAINING.lstrip())
    else:
        text += TINY_TRAINING
    body = {"text": text, "version": read["version"], "replace": True}
    ok(client.put(f"/api/train/experiments/{name}/text", json=body))


def test_split_and_experiments(client, data):
    make_list(client, data, boxed=True)
    drawn = ok(
        client.post(
            "/api/train/split", json={"list": "clips", "shares": [1, 1, 1], "draw": 3}
        )
    )
    assert sorted(drawn["train"] + drawn["val"] + drawn["test"]) == ["1", "2", "3"]
    assert drawn["name"] == "split-3"
    refused = client.post(
        "/api/train/split", json={"list": "clips", "shares": [1, 0, 0]}
    )
    assert refused.status_code == 400

    made = write_experiment(client, epochs=3)
    assert made["folds"][0]["train"] == ["1"] and made["folds"][0]["epochs"] == 3
    assert made["machine"] == {"device": "cpu", "amp": "off", "num_workers": 0}
    asked(
        client.post(
            "/api/train/experiments",
            json={"name": "held-out", "list": "clips", "train": ["1"], "test": ["3"]},
        ),
        "experiment_exists",
    )
    assert [e["name"] for e in ok(client.get("/api/train/experiments"))] == ["held-out"]

    read = ok(client.get("/api/train/experiments/held-out/text"))
    broken = {"text": "seeds = [1]\n", "version": read["version"], "replace": True}
    response = client.put("/api/train/experiments/held-out/text", json=broken)
    assert (response.status_code, response.json()["reason"]) == (
        400,
        "invalid_experiment",
    )
    edited = read["text"].replace("seeds = [1]", "seeds = [1, 2]")
    body = {"text": edited, "version": read["version"]}
    response = client.put("/api/train/experiments/held-out/text", json=body)
    assert asked(response, "experiment_exists")["runs"] == 0
    saved = ok(
        client.put(
            "/api/train/experiments/held-out/text", json=body | {"replace": True}
        )
    )
    assert saved["experiment"]["seeds"] == [1, 2]
    response = client.put(
        "/api/train/experiments/held-out/text", json=body | {"replace": True}
    )
    assert asked(response, "experiment_changed")["version"] == saved["version"]

    new = {"text": edited, "version": None}
    made = ok(client.put("/api/train/experiments/copy/text", json=new))
    assert made["experiment"]["name"] == "copy"


def test_experiments_calibrate_on_their_validation_sessions(client, data):
    make_list(client, data, boxed=True)
    write_experiment(client)
    text = (client.zephyr.project.experiments_dir / "held-out.toml").read_text()
    params = tomllib.loads(text)["fold"][0]["train_params"]
    grid = params["head_thresholds"]  # 0.20 to 0.85 in steps of 0.05
    assert (len(grid), grid[0], grid[7], grid[-1]) == (14, 0.2, 0.55, 0.85)

    alone = {
        "name": "no-val",
        "list": "clips",
        "train": ["1", "2"],
        "test": ["3"],
    }
    body = asked(client.post("/api/train/experiments", json=alone), "no_validation")
    assert "calibration" in body["detail"]
    assert not (client.zephyr.project.experiments_dir / "no-val.toml").exists()
    made = ok(
        client.post(
            "/api/train/experiments", json=alone | {"confirm_no_validation": True}
        )
    )
    assert made["name"] == "no-val"
    written = (client.zephyr.project.experiments_dir / "no-val.toml").read_text()
    assert "head_thresholds" not in written and "[fold.val]" not in written


def test_a_smoke_run_through_the_api(client, data):
    make_list(client, data, boxed=True)
    write_experiment(client)
    tiny(client)

    response = client.post("/api/train/preprocess", json={"experiment": "held-out"})
    need = asked(response, "cache_space")
    assert need["todo"] == 3 and need["need_bytes"] > 0 and need["free_bytes"] > 0, {
        k: need[k] for k in ("todo", "cached", "unknown")
    }
    shown = ok(client.get("/api/train/experiments/held-out/cache"))
    counts = ("need_bytes", "todo", "cached", "unknown")
    assert {k: shown[k] for k in counts} == {k: need[k] for k in counts}
    assert shown["free_bytes"] > 0

    body = {"experiment": "held-out", "mode": "smoke", "device": "cpu"}
    asked(client.post("/api/train/runs", json=body), "cache_space")
    started = client.post("/api/train/runs", json=body | {"confirm_cache": True})
    queued = ok(
        client.get(f"/api/train/runs/{ok(started)['runs'][0]}")
    )  # before any file
    assert queued["queued"] or queued["running"] or queued["trained"]
    record = finished(client, started)
    assert [j.command for j in record.jobs] == ["preprocess", "run"]
    cached = ok(client.get("/api/train/experiments/held-out/cache"))
    assert (cached["todo"], cached["cached"]) == (0, 3)
    shown = ok(client.get(f"/api/jobs/{record.id}/snippets"))["snippets"]
    assert (
        shown and {"epoch", "clips"} <= set(shown[0]) and shown[0]["clips"][0]["signal"]
    )
    runs = ok(client.get("/api/train/runs"))
    assert len(runs) == 1
    run = runs[0]
    assert (
        run["smoke"]
        and run["trained"]
        and run["finished"]
        and run["experiment"] == "held-out"
    )
    assert run["checkpoint"].endswith("/best.pt") and run["scores"] == ["test"]
    # the form's threshold grid calibrated it on the validation session
    assert (Path(run["checkpoint"]).parent / "qc-reference.json").is_file()
    assert run["label"] == "held-out · seed 1 · smoke"

    history = ok(client.get(f"/api/train/runs/{run['id']}/history"))
    assert history["next"] == 1 and "train_loss" in history["rows"][0]
    scores = ok(client.get(f"/api/train/runs/{run['id']}/scores/test"))
    assert scores["groups"] and scores["clips"]
    clip = scores["clips"][0]["clip_id"]
    trace = ok(
        client.get(
            f"/api/train/runs/{run['id']}/trace", params={"clip": clip, "px": 50}
        )
    )
    assert 0 < len(trace["prediction"]["t"]) <= 100 and trace["truth"] is not None

    asked(client.post("/api/train/runs", json=body), "runs_exist")
    asked(client.post(f"/api/train/runs/{run['id']}/evaluate", json={}), "rescore")
    rescored = client.post(
        f"/api/train/runs/{run['id']}/evaluate", json={"rescore": True, "device": "cpu"}
    )
    record = finished(client, rescored)
    assert (
        "--evaluate-only" in record.jobs[-1].argv and "--smoke" in record.jobs[-1].argv
    )


def fake_run(
    root: Path, experiment: str, *, scored: bool = False, smoke: bool = False
) -> Path:
    """A run folder as ``zephyr run`` leaves it, without training: a history of one
    epoch, a ``last.pt`` (and an ``evaluation.json`` when *scored*)."""
    run = root / "runs" / experiment / ("smoke" if smoke else "") / "fold" / "seed-1"
    if not smoke:
        run = root / "runs" / experiment / experiment / "seed-1"
    run.mkdir(parents=True)
    row = {
        "epoch": 0,
        "train_loss": 1.0,
        "val_loss": float("nan"),
        "since_best": 0,
        "seconds": 2.0,
    }
    (run / "history.json").write_text(json.dumps([row]).replace("NaN", "NaN"))
    (run / "last.pt").write_bytes(b"")
    if scored:
        (run / "evaluation.json").write_text(json.dumps({"groups": {}, "clips": []}))
    return run


def test_running_again_asks_first(client, data):
    make_list(client, data, boxed=True)
    write_experiment(client)
    root = client.zephyr.project.root
    run = fake_run(root, "held-out")
    body = {"experiment": "held-out", "mode": "run", "confirm_cache": True}
    found = asked(client.post("/api/train/runs", json=body), "runs_exist")
    assert found["smoke"] is False and found["runs"][0]["label"] == "held-out · seed 1"
    (run / "evaluation.json").write_text("{}")
    resume = {"experiment": "held-out", "mode": "resume", "confirm_cache": True}
    assert asked(client.post("/api/train/runs", json=resume), "rescore")["runs"]

    summary = ok(client.get(f"/api/train/runs/{key_of(posix(run))}"))
    assert summary["epochs"] == 1 and summary["experiment"] == "held-out"
    assert summary["finished"] and not summary["stopped"]
    rows = ok(client.get(f"/api/train/runs/{summary['id']}/history"))["rows"]
    assert rows[0]["val_loss"] is None


def test_runs_outside_the_project_are_never_written(client, data, tmp_path):
    make_list(client, data, boxed=True)
    write_experiment(client)
    path = client.zephyr.project.experiments_dir / "held-out.toml"
    path.write_text(
        path.read_text().replace(
            'output_dir = "../runs/held-out"',
            f'output_dir = "{(tmp_path / "elsewhere").as_posix()}"',
        )
    )
    body = {"experiment": "held-out", "mode": "smoke"}
    response = client.post("/api/train/runs", json=body)
    assert (response.status_code, response.json()["reason"]) == (400, "runs_outside")


def test_the_run_stream_replays_then_ends_with_the_server(client, data):
    run = fake_run(client.zephyr.project.root, "held-out")
    client.zephyr.log.close()  # the server stopping: the stream sends what it has, then ends
    with client.stream("GET", f"/api/train/runs/{key_of(posix(run))}/events") as stream:
        text = "".join(stream.iter_text())
    kinds = [e.split("\n")[0] for e in text.strip().split("\n\n")]
    assert kinds == ["event: history", "event: status"]
    history = json.loads(text.split("data: ", 1)[1].split("\n")[0])
    assert history["next"] == 1


def test_an_open_run_stream_does_not_hold_the_shutdown(tmp_path):
    import httpx

    from zephyr.app import make_server
    from zephyr.app.server import create_app

    project = Project.open(tmp_path / "project", create=True)
    run = fake_run(project.root, "held-out")
    state = AppState(project=project, token="t", recent_file=tmp_path / "app.json")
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
        url = f"http://127.0.0.1:{port}/api/train/runs/{key_of(posix(run))}/events?token=t"
        with httpx.stream("GET", url, timeout=20) as response:
            seen.extend(response.iter_text())
        seen.append("ended")

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while not any("event: status" in s for s in seen):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    started = time.monotonic()
    server.should_exit = True
    serving.join(10)
    assert not serving.is_alive()
    assert time.monotonic() - started < 1.5
    reader.join(5)
    assert seen[-1] == "ended"


def test_train_routes_need_a_project(tmp_path):
    with make_client(tmp_path, None) as client:
        for url in ("/api/train/experiments", "/api/train/runs"):
            response = client.get(url)
            assert (response.status_code, response.json()["reason"]) == (
                400,
                "no_project",
            )
        response = client.get("/api/train/runs", headers={"Authorization": "Bearer no"})
        assert response.status_code == 401


def test_a_trace_with_no_samples_or_a_bad_window_is_refused(tmp_path, monkeypatch):
    project = Project.open(tmp_path / "project", create=True)
    run = project.root / "runs" / "r"
    run.mkdir(parents=True)
    (run / "history.json").write_text("[]")
    empty = {"time": [], "signal": [], "truth": None, "onset": None}
    monkeypatch.setattr(Project, "scored_trace", lambda self, run, clip: empty)
    url = f"/api/train/runs/{key_of(posix(run))}/trace"
    with make_client(tmp_path, project) as client:
        for bad in ("nan", "inf", "-inf"):
            for name in ("t0", "t1"):
                response = client.get(url, params={"clip": "c", name: bad})
                assert response.status_code == 400, (name, bad, response.text)
        response = client.get(url, params={"clip": "c"})
        assert response.status_code == 404, response.text

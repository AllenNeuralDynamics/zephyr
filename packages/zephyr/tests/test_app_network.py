"""Change network: a set copied for another checkpoint, the copied set untouched."""

import shutil

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _synthetic import HAS_FFMPEG
from test_app_measure import checkpoint, make_set, trained, videos  # noqa: F401

pytest_plugins = ["_app"]
pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")


def snapshot(folder):
    """Every file of *folder* and its bytes."""
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def other_network(trained, out, *, target=(128, 96), crop=48):  # noqa: F811
    """A copy of the run's checkpoint that says other frames and another crop."""
    import torch

    state = torch.load(checkpoint(trained), map_location="cpu", weights_only=False)
    state["feature_config"]["target_size"] = list(target)
    for clip_list in state["config"]["train_clip_lists"]:
        for clip in clip_list.get("clip", []):
            if clip.get("box"):
                clip["box"] = [0, 0, crop, crop]
    torch.save(state, out)
    return out


@pytest.fixture
def placed(client, trained, tmp_path):  # noqa: F811
    """The set ``mice`` with its first video's crop placed and a fake prediction."""
    make_set(client, trained, videos(trained, tmp_path / "videos"))
    first = client.get("/api/measure/sets/mice").json()["videos"][0]
    url = f"/api/measure/sets/mice/boxes/{first['key']}"
    assert client.put(url, json={"cx": 32, "cy": 24}).status_code == 200
    folder = client.zephyr.project.predictions_dir / "mice"
    (folder / f"{first['stem']}.prediction.parquet").write_bytes(b"made before")
    return folder


def test_a_copy_for_same_sizes_keeps_crops(client, trained, placed, tmp_path):  # noqa: F811
    same = tmp_path / "nets" / "again.pt"
    same.parent.mkdir()
    shutil.copy(checkpoint(trained), same)
    before = snapshot(placed)
    body = {"checkpoint": same.as_posix()}
    plan = client.post("/api/measure/sets/mice/copy/plan", json=body)
    assert plan.status_code == 200, plan.text
    assert plan.json() | {"frame": None} == {
        "videos": 2,
        "placed": 1,
        "carry": True,
        "why": None,
        "frame": None,
        "crop": [32, 32],
    }
    made = client.post(
        "/api/measure/sets/mice/copy", json=body | {"name": "mice-again"}
    )
    assert made.status_code == 200, made.text
    assert (made.json()["name"], made.json()["carried"]) == ("mice-again", True)
    assert made.json()["job"] is None  # the frames are the project's, read already
    assert snapshot(placed) == before

    copy = client.get("/api/measure/sets/mice-again").json()
    assert copy["checkpoint"] == same.resolve().as_posix()
    assert [v["placed"] for v in copy["videos"]] == [True, False]
    assert not any(v["predicted"] for v in copy["videos"])  # nothing predicted
    sets = {s["name"]: s for s in client.get("/api/session").json()["project"]["sets"]}
    assert sets["mice"]["checkpoint"] == checkpoint(trained)
    assert sets["mice-again"]["checkpoint"] == same.resolve().as_posix()
    log = [e["text"] for e in client.zephyr.log.since(0)[0]]
    assert any("Made the set mice-again from mice" in t for t in log)


def test_a_copy_for_other_sizes_has_no_crop(client, trained, placed, tmp_path):  # noqa: F811
    other = other_network(trained, tmp_path / "other.pt")
    before = snapshot(placed)
    plan = client.post(
        "/api/measure/sets/mice/copy/plan", json={"checkpoint": other.as_posix()}
    ).json()
    assert (plan["carry"], plan["frame"][1], plan["crop"]) == (
        False,
        [128, 96],
        [32, 48],
    )
    assert plan["why"] == "its frames are 128x96, not 64x48"
    body = {"checkpoint": other.as_posix(), "name": "mice-other"}
    made = client.post("/api/measure/sets/mice/copy", json=body)
    assert made.status_code == 200, made.text
    assert made.json()["carried"] is False
    assert snapshot(placed) == before
    copy = client.get("/api/measure/sets/mice-other").json()
    assert (copy["frame"], copy["box_size"]) == ([128, 96], 48)
    assert not any(v["placed"] for v in copy["videos"])
    text = (placed.parent / "mice-other" / "videos.toml").read_text()
    assert "box =" not in text and "every box must be 48x48" in text


def test_taken_name_or_bad_network_make_nothing(client, trained, placed, tmp_path):  # noqa: F811
    before = snapshot(placed)
    predictions = placed.parent
    (predictions / "old").mkdir()  # a folder, even without a list, is not reused
    for name in ("mice", "old"):
        body = {"checkpoint": checkpoint(trained), "name": name}
        taken = client.post("/api/measure/sets/mice/copy", json=body)
        assert (taken.status_code, taken.json()["reason"]) == (409, "set_exists")
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a network")
    for bad in (junk, tmp_path / "missing.pt"):
        body = {"checkpoint": bad.as_posix(), "name": "mice-bad"}
        refused = client.post("/api/measure/sets/mice/copy", json=body)
        assert (refused.status_code, refused.json()["reason"]) == (
            400,
            "bad_checkpoint",
        )
        assert not (predictions / "mice-bad").exists()
        plan = client.post("/api/measure/sets/mice/copy/plan", json=body)
        assert plan.status_code == 400
    assert (
        "cannot read"
        in client.post(
            "/api/measure/sets/mice/copy",
            json={"checkpoint": junk.as_posix(), "name": "mice-bad"},
        ).json()["detail"]
    )
    for bad_name in ("../x", "con", ""):
        body = {"checkpoint": checkpoint(trained), "name": bad_name}
        assert client.post("/api/measure/sets/mice/copy", json=body).status_code == 400
    assert sorted(p.name for p in predictions.iterdir()) == ["mice", "old"]
    assert snapshot(placed) == before


def test_copy_routes_need_the_token(client, placed):
    body = {"checkpoint": "x.pt", "name": "y"}
    for path in ("/api/measure/sets/mice/copy", "/api/measure/sets/mice/copy/plan"):
        assert (
            client.post(path, json=body, headers={"Authorization": ""}).status_code
            == 401
        )

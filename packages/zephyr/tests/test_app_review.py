"""The browser app's review routes on a prediction written by hand (no network): the
trace's DSP peaks, troughs and rate, the original video (``media``) and its clock."""

import itertools

import numpy as np
import pandas as pd
import pytest

pytest_plugins = ["_app"]

from zephyr.rates import breath_rates
from zephyr.signal import trace_events

FS = 60.0
ORIGIN = 100.0


def write_prediction(folder, seconds: float = 20.0, *, frames=None, signal=None):
    """A ``*.prediction.parquet`` of a 3 Hz breath at 60 Hz, its inhales on the peaks."""
    n = int(seconds * FS)
    time = ORIGIN + np.arange(n) / FS
    if signal is None:
        rng = np.random.default_rng(0)
        signal = np.sin(2 * np.pi * 3 * (time - ORIGIN)) + 0.05 * rng.normal(size=n)
    inhale = np.zeros(n, bool)
    inhale[5::20] = True
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "video_face_1_part_1.prediction.parquet"
    pd.DataFrame(
        {
            "time": time,
            "frame": np.arange(n) if frames is None else frames,
            "signal": signal,
            "onset": inhale.astype(float),
            "inhale": inhale,
        }
    ).to_parquet(path, index=False)
    return path


def trace(client, **params):
    url = "/api/measure/sets/review/videos/video_face_1_part_1/trace"
    response = client.get(url, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_the_trace_carries_the_dsp_peaks_troughs_and_the_rate(client):
    path = write_prediction(client.zephyr.project.predictions_dir / "review")
    table = pd.read_parquet(path)
    time, signal = table["time"].to_numpy(), table["signal"].to_numpy()
    peaks, troughs = trace_events(time, signal)
    inhales = time[table["inhale"].to_numpy()]

    whole = trace(client)
    assert whole["peaks"] == pytest.approx(list(time[peaks] - ORIGIN))
    assert whole["troughs"] == pytest.approx(list(time[troughs] - ORIGIN))
    assert 55 <= len(whole["peaks"]) <= 65  # 3 Hz for 20 s
    # 20 s in 1200 buckets: each breath is its own bin.
    assert whole["rate"]["start"] == pytest.approx(list(inhales[:-1] - ORIGIN))
    assert whole["rate"]["end"] == pytest.approx(list(inhales[1:] - ORIGIN))
    assert whole["rate"]["hz"] == pytest.approx(list(breath_rates(inhales)))

    span = trace(client, t0=5, t1=8, px=2)
    for series in (span["peaks"], span["troughs"]):
        assert series and all(5 <= t <= 8 for t in series)
    rate = span["rate"]
    assert len(rate["start"]) == len(rate["end"]) == len(rate["hz"]) > 0
    assert all(e > 5 and s < 8 for s, e in zip(rate["start"], rate["end"]))
    # 3 s in 2 buckets: 16 of them are 24 s, so 15 s bins.
    assert all(e - s == pytest.approx(15.0) for s, e in zip(rate["start"], rate["end"]))
    assert rate["hz"] == pytest.approx([3.0] * len(rate["hz"]))


def test_a_trace_whose_peaks_cannot_be_found_has_none(client):
    folder = client.zephyr.project.predictions_dir / "review"
    signal = np.zeros(int(20 * FS))
    signal[100] = np.nan
    write_prediction(folder, signal=signal)
    found = trace(client)
    assert (found["peaks"], found["troughs"]) == ([], [])
    assert len(found["rate"]["hz"]) > 0  # from the network's inhales, not the DSP


def test_the_trace_route_stays_fast_on_a_long_video(client):
    import time

    write_prediction(client.zephyr.project.predictions_dir / "review", seconds=300)
    trace(client)  # read and analysed once
    took = []
    for t0 in range(0, 270, 10):
        start = time.perf_counter()
        found = trace(client, t0=t0, t1=t0 + 30, px=1200)
        took.append(time.perf_counter() - start)
    assert len(found["rate"]["hz"]) <= 1200
    assert np.median(took) < 0.05, took


@pytest.fixture
def listed(client, tmp_path):
    """A set ``review`` listing one 2 s video at 60 frames per second, predicted."""
    from _clipfiles import write_list
    from _synthetic import HAS_FFMPEG, make_clip

    if not HAS_FFMPEG:
        pytest.skip("needs ffmpeg")
    video = make_clip(tmp_path / "videos", 1, 1, seconds=2.0, thermistor=False)
    folder = client.zephyr.project.predictions_dir / "review"
    write_list(
        folder / "videos.toml", [video], box=(16, 8, 32, 32), target_size=(64, 48)
    )
    write_prediction(folder, seconds=2.0)
    return video


def media(client, stem="video_face_1_part_1", **headers):
    return client.get(f"/api/measure/sets/review/videos/{stem}/media", headers=headers)


def test_media_serves_the_listed_video_whole_or_by_range(client, listed):
    data = listed.read_bytes()
    whole = media(client)
    assert whole.status_code == 200
    assert whole.content == data
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes"
    part = media(client, Range="bytes=0-99")
    assert part.status_code == 206
    assert part.content == data[:100]
    assert part.headers["content-range"] == f"bytes 0-99/{len(data)}"
    tail = media(client, Range="bytes=-10")
    assert (tail.status_code, tail.content) == (206, data[-10:])
    # a <video> element sends no header: the token comes in the query
    url = "/api/measure/sets/review/videos/video_face_1_part_1/media"
    bare = {"Authorization": ""}
    assert client.get(f"{url}?token=test-token", headers=bare).status_code == 200
    assert client.get(url, headers=bare).status_code == 401


def test_media_serves_only_videos_of_the_list(client, listed):
    (listed.parent / "video_face_2_part_1.mp4").write_bytes(b"not listed")
    assert media(client, "video_face_2_part_1").status_code == 404
    assert media(client, "C:video_face_1_part_1").status_code == 400
    assert media(client, "..").status_code in (400, 404)
    assert client.get("/api/measure/sets/nope/videos/x/media").status_code == 404


def test_the_clock_maps_trace_time_to_frames_of_the_container(client, listed):
    url = "/api/measure/sets/review/videos/video_face_1_part_1/clock"
    clock = client.get(url).json()
    assert clock["frames"] == 120
    assert clock["duration"] == pytest.approx(2.0, abs=0.05)
    assert len(clock["t"]) == len(clock["frame"]) == 120
    assert clock["t"][0] == 0 and clock["frame"][:2] == [0, 1]
    assert clock["frame"][-1] == 119
    assert clock["t"][-1] == pytest.approx(119 / FS)

    folder = client.zephyr.project.predictions_dir / "review"
    frames = np.repeat(np.arange(5000), 2)  # a long prediction, two rows per frame
    write_prediction(folder, seconds=len(frames) / FS, frames=frames)
    long = client.get(url).json()
    assert len(long["t"]) == len(long["frame"]) <= 2000
    assert np.all(np.diff(long["t"]) > 0) and np.all(np.diff(long["frame"]) >= 0)
    assert (long["frame"][0], long["frame"][-1]) == (0, 4999)

    (folder / "video_face_1_part_1.prediction.parquet").unlink()
    assert client.get(url).status_code == 404


def fragmented(path, seconds: float = 3.0):
    """An H.264 MP4 of one fragment per keyframe (every 30 frames at 60 per second), as
    recording software writes them."""
    import subprocess

    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi"]
        + ["-i", f"testsrc=size=64x48:rate=60:duration={seconds}"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30"]
        + ["-movflags", "frag_keyframe+empty_moov+default_base_moof", str(path)],
        check=True,
    )
    return path


def test_fragments_lists_a_fragmented_mp4s_pieces(tmp_path):
    from _synthetic import HAS_FFMPEG

    from zephyr.app.mp4 import fragments

    if not HAS_FFMPEG:
        pytest.skip("needs ffmpeg")
    video = fragmented(tmp_path / "frag.mp4")
    found = fragments(video)
    assert found["mime"].startswith('video/mp4; codecs="avc1.')
    pieces = found["fragments"]
    assert len(pieces) == 6  # 3 s, a keyframe each half second
    assert found["init"] == [0, pieces[0][1]]
    assert pieces[-1][2] <= video.stat().st_size  # an mfra may follow
    for (_, _, end), (_, start, _) in itertools.pairwise(pieces):
        assert end == start  # each fragment ends where the next starts
    assert [t for t, _, _ in pieces] == pytest.approx([0, 0.5, 1, 1.5, 2, 2.5])
    data = video.read_bytes()
    assert data[4:8] == b"ftyp"
    assert all(data[s + 4 : s + 8] == b"moof" for _, s, _ in pieces)


def test_fragments_is_null_for_a_video_the_browser_reads_whole(client, listed):
    from zephyr.app.mp4 import fragments

    assert fragments(listed) is None  # an ordinary MP4: its moov indexes every frame
    url = "/api/measure/sets/review/videos/video_face_1_part_1/fragments"
    response = client.get(url)
    assert response.status_code == 200 and response.json() is None
    fragmented(listed)  # the same video, now fragmented
    found = client.get(url).json()
    assert found["fragments"] and found["init"][0] == 0
    assert client.get(url.replace("face_1", "face_2")).status_code == 404


def test_fragments_reads_boxes_of_64_bit_sizes(tmp_path):
    """A box may give its size in 64 bits (``size == 1``, a 16-byte header): its
    payload starts after those 16 bytes."""
    import struct

    from _synthetic import HAS_FFMPEG

    from zephyr.app.mp4 import fragments

    if not HAS_FFMPEG:
        pytest.skip("needs ffmpeg")
    data = fragmented(tmp_path / "frag.mp4").read_bytes()
    out, at = bytearray(), 0
    while at < len(data):
        size, kind = struct.unpack_from(">I4s", data, at)
        payload = data[at + 8 : at + size]
        if kind in (b"moov", b"moof", b"mdat"):
            out += struct.pack(">I4sQ", 1, kind, len(payload) + 16) + payload
        else:
            out += data[at : at + size]
        at += size
    video = tmp_path / "large.mp4"
    video.write_bytes(bytes(out))
    found = fragments(video)
    assert found is not None
    pieces = found["fragments"]
    assert [t for t, _, _ in pieces] == pytest.approx([0, 0.5, 1, 1.5, 2, 2.5])
    assert all(out[s + 4 : s + 8] == b"moof" for _, s, _ in pieces)

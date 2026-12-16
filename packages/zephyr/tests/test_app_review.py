"""The browser app's review routes on a prediction written by hand (no network): the
trace's DSP peaks, troughs and rate, the original video (``media``) and its clock."""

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
    assert whole["rate"]["t"] == pytest.approx(list(inhales[:-1] - ORIGIN))
    assert whole["rate"]["hz"] == pytest.approx(list(breath_rates(inhales)))

    span = trace(client, t0=5, t1=8, px=2)
    for series in (span["peaks"], span["troughs"], span["rate"]["t"]):
        assert series and all(5 <= t <= 8 for t in series)
    assert len(span["rate"]["t"]) == len(span["rate"]["hz"]) <= 2
    assert span["rate"]["hz"] == pytest.approx([3.0] * len(span["rate"]["hz"]))


def test_a_trace_whose_peaks_cannot_be_found_has_none(client):
    folder = client.zephyr.project.predictions_dir / "review"
    signal = np.zeros(int(20 * FS))
    signal[100] = np.nan
    write_prediction(folder, signal=signal)
    found = trace(client)
    assert (found["peaks"], found["troughs"]) == ([], [])
    assert len(found["rate"]["t"]) > 0  # from the network's inhales, not the DSP


def test_the_trace_route_stays_fast_on_a_long_video(client):
    import time

    write_prediction(client.zephyr.project.predictions_dir / "review", seconds=300)
    trace(client)  # read and analysed once
    took = []
    for t0 in range(0, 270, 10):
        start = time.perf_counter()
        found = trace(client, t0=t0, t1=t0 + 30, px=1200)
        took.append(time.perf_counter() - start)
    assert len(found["rate"]["t"]) <= 1200
    assert np.median(took) < 0.05, took

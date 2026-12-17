"""The label editor's headless numbers (``zephyr.app.label_view``), shared by the Qt
Breathing page and the browser app's Labels step."""

import numpy as np
import pandas as pd

from zephyr.app.label_view import (
    HIST_MAX_HZ,
    bin_width,
    event_table,
    histograms,
    outline,
    rate_flags,
    rate_series,
    rate_track,
)


def test_outline_keeps_each_buckets_extremes():
    t = np.arange(1000) / 100
    x = np.sin(t * 7)
    times, lo, hi = outline(t, x, 50)
    assert len(times) == len(lo) == len(hi) == 50
    assert lo.min() == x.min() and hi.max() == x.max() and (lo <= hi).all()


def test_rates_bins_and_flags():
    onsets = np.array([0.0, 0.25, 0.5, 1.5, 1.52])
    rates = rate_track(onsets)
    assert rates.tolist() == [4.0, 4.0, 1.0, HIST_MAX_HZ]  # 50 Hz, cut at 20
    assert rate_track(np.array([1.0])).size == 0
    x, y = rate_flags(onsets, rates, (2.0, 15.0))
    assert x.tolist() == [1.0, 1.51] and y.tolist() == [1.0, HIST_MAX_HZ]
    assert bin_width(120.0) == 1.0 and bin_width(600.0) == 4.0
    x, y, binned = rate_series(onsets, rates, 0.0, 0.01)
    assert not binned and x.tolist() == onsets[:-1].tolist()
    x, y, binned = rate_series(onsets, rates, 0.0, 1.0)
    assert binned and y.tolist() == [3.0, HIST_MAX_HZ]


def test_histograms_split_the_band_and_survive_no_breaths():
    stats = {
        "rates": np.array([1.0, 3.0, 3.2, 30.0]),
        "mean": 9.3,
        "ie": [0.1, 0.2],
        "ei": [],
    }
    hists = histograms(stats, (2.0, 15.0))
    rate = hists["rate"]
    assert rate["inside"].sum() == 2 and rate["outside"].sum() == 2
    assert rate["outside"][-1] == 1  # above 20 Hz counts in the last bin
    assert (
        len(hists["ie"]["counts"]) == 40
        and hists["ie"]["median"] == 0.15000000000000002
    )
    assert hists["ei"]["counts"].tolist() == [0] and np.isnan(hists["ei"]["median"])


def test_event_table_rates_start_at_inhales():
    rows = pd.DataFrame(
        {
            "time": [0.0, 0.1, 0.5, 0.6, 1.0],
            "kind": ["inhale", "exhale"] * 2 + ["inhale"],
        }
    )
    onsets = np.array([0.0, 0.5, 1.0])
    table = event_table(rows, onsets, flagged=[0.5])
    assert table["kind"].tolist() == ["inhale", "exhale", "inhale", "exhale", "inhale"]
    assert (
        table["rate"][0] == 2.0
        and np.isnan(table["rate"][1])
        and np.isnan(table["rate"][4])
    )
    assert table["flagged"].tolist() == [False, False, True, False, False]

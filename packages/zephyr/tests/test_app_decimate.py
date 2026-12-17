"""The browser app's trace decimation: a min/max envelope per screen bucket."""

import numpy as np

from zephyr.app.decimate import envelope


def test_a_spike_one_sample_wide_survives_in_hi():
    t = np.arange(100_000) / 60.0
    y = np.zeros_like(t)
    y[54_321] = 9.0
    y[12_345] = -7.0
    centres, lo, hi = envelope(t, y, t[0], t[-1], 50)
    assert len(centres) == len(lo) == len(hi) <= 50
    assert hi.max() == 9.0
    assert lo.min() == -7.0
    assert np.all(np.diff(centres) > 0)
    assert centres[0] >= t[0] and centres[-1] <= t[-1]


def test_more_buckets_than_samples_returns_the_samples():
    t = np.linspace(0, 1, 11)
    y = np.sin(t)
    centres, lo, hi = envelope(t, y, 0.0, 1.0, 500)
    np.testing.assert_array_equal(centres, t)
    np.testing.assert_array_equal(lo, y)
    np.testing.assert_array_equal(hi, y)


def test_only_the_span_is_bucketed_and_empty_buckets_are_dropped():
    t = np.r_[np.arange(0, 10, 0.01), np.arange(20, 30, 0.01)]  # a gap 10..20 s
    y = np.cos(t)
    centres, lo, hi = envelope(t, y, 5.0, 25.0, 20)
    assert len(centres) == 10  # 5..10 and 20..25: the buckets in the gap are empty
    assert np.all((centres > 5.0) & (centres < 25.0))
    assert np.all(lo <= hi)


def test_an_empty_span_returns_empty_arrays():
    t = np.arange(10.0)
    for t0, t1 in ((20.0, 30.0), (5.0, 5.0), (6.0, 4.0)):
        centres, lo, hi = envelope(t, t, t0, t1, 100)
        assert len(centres) == len(lo) == len(hi) == 0
    centres, lo, hi = envelope(np.empty(0), np.empty(0), 0.0, 1.0, 10)
    assert len(centres) == 0


def test_rate_bins_are_the_breaths_when_zoomed_in():
    from zephyr.app.decimate import rate_bins

    onsets = np.array([0.0, 0.25, 0.75, 1.0, 4.0, 4.5])  # 1.0..4.0 is a pause
    start, end, hz = rate_bins(onsets, 0.0, 5.0, 1000)
    assert list(start) == [0.0, 0.25, 0.75, 4.0]
    assert list(end) == [0.25, 0.75, 1.0, 4.5]
    assert list(hz) == [4.0, 2.0, 4.0, 2.0]
    start, end, hz = rate_bins(onsets, 0.5, 0.8, 1000)  # breaths touching the span
    assert (list(start), list(end)) == ([0.25, 0.75], [0.75, 1.0])


def test_rate_bins_widen_with_the_view_on_fixed_edges_and_keep_gaps():
    from zephyr.app.decimate import RATE_BIN_PX, rate_bins

    onsets = np.r_[np.arange(0, 30, 0.25), np.arange(40, 60, 0.5)]  # 30..40: a pause
    px = 300  # 60 s in 300 buckets: 16 of them are 3.2 s, so 2 s bins
    start, end, hz = rate_bins(onsets, 0.0, 60.0, px)
    assert RATE_BIN_PX * 60 / px >= 2 > RATE_BIN_PX * 60 / px / 2.5
    assert np.allclose(end - start, 2.0) and np.allclose(start % 2.0, 0)
    assert np.all(np.diff(start) > 0)
    assert not np.any((start >= 30) & (start < 40))  # the pause stays a gap
    assert np.allclose(hz[start < 30], 4.0) and np.allclose(hz[start >= 40], 2.0)
    # Panned by 1 s the bins keep their edges.
    moved = rate_bins(onsets, 1.0, 61.0, px)[0]
    assert set(moved) <= set(start) | {60.0}


def test_rate_bins_of_too_few_onsets_or_an_empty_span_are_empty():
    from zephyr.app.decimate import rate_bins

    for args in ((np.array([1.0]), 0, 5, 10), (np.arange(5.0), 3, 3, 10)):
        assert all(len(a) == 0 for a in rate_bins(*args))

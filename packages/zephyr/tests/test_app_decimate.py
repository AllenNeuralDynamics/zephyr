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


def test_means_keep_few_points_and_average_many_per_bucket():
    from zephyr.app.decimate import means

    t = np.array([0.5, 1.0, 2.0, 9.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert [list(a) for a in means(t, y, 0.8, 9.0, 10)] == [[1, 2, 9], [2, 3, 4]]
    t = np.arange(1000) / 10
    found_t, found_y = means(t, 2 * t, 0, 100, 7)
    assert len(found_t) == len(found_y) <= 7
    assert np.allclose(found_y, 2 * found_t)  # a mean of a line stays on it
    assert all(len(a) == 0 for a in means(t, t, 50, 40, 7))

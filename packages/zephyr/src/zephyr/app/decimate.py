"""Traces cut down to what a screen can show (numpy only).

:func:`envelope` keeps, for each of ``px`` equal-width buckets of a time span, the
lowest and highest value in it, so a one-sample spike still shows; with no more samples
in the span than buckets it returns the samples themselves. :func:`rate_bins` gives the
breathing rate as bins, each with its own start and end.
"""

import numpy as np


def _span(t: np.ndarray, t0: float, t1: float) -> slice:
    """The rows of sorted *t* inside ``[t0, t1]``."""
    return slice(
        int(np.searchsorted(t, t0, "left")), int(np.searchsorted(t, t1, "right"))
    )


def envelope(
    t: np.ndarray, y: np.ndarray, t0: float, t1: float, px: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(centres, lo, hi)`` of *y* (sampled at sorted times *t*) over ``[t0, t1]``
    in *px* equal-width buckets: each non-empty bucket's centre, minimum and maximum.
    At most *px* samples in the span: the samples, ``lo`` and ``hi`` both *y*. An empty
    span (or ``t1 <= t0``): three empty arrays."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    empty = np.empty(0)
    if px < 1 or not t1 > t0 or not len(t):
        return empty, empty, empty
    rows = _span(t, t0, t1)
    t, y = t[rows], y[rows]
    if len(t) <= px:
        return t.copy(), y.copy(), y.copy()
    width = (t1 - t0) / px
    bucket = np.minimum(((t - t0) / width).astype(np.int64), px - 1)
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    lo = np.minimum.reduceat(y, starts)
    hi = np.maximum.reduceat(y, starts)
    centres = t0 + (bucket[starts] + 0.5) * width
    return centres, lo, hi


MAX_BREATH = 2.0
"""A time between inhales longer than this (seconds) is a pause, not a breath: no rate."""

RATE_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0)
"""The rate bins' widths (seconds) as the view widens, as the QC dashboard's."""

RATE_BIN_PX = 16
"""A rate bin is the widest :data:`RATE_STEPS` width at most this many buckets wide."""


def rate_bins(
    onsets: np.ndarray,
    t0: float,
    t1: float,
    px: int,
    max_breath: float = MAX_BREATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(start, end, hz)`` of the breathing rate over ``[t0, t1]`` as bins.

    A breath runs from one inhale onset (sorted *onsets*) to the next, at
    ``1 / its length``; one longer than *max_breath* is a pause and has no bin. Each
    breath touching the span is its own bin while :data:`RATE_BIN_PX` of the span's
    *px* buckets are under half a second; wider, the bins are the widest
    :data:`RATE_STEPS` width that fits in that many buckets, on multiples of it from
    0 (so they keep still while panning), each holding the mean rate of the breaths
    whose middle falls in it. A bin with no breath is left out: a gap."""
    onsets = np.asarray(onsets, float)
    empty = np.empty(0)
    if px < 1 or not t1 > t0 or len(onsets) < 2:
        return empty, empty, empty
    start, end = onsets[:-1], onsets[1:]
    length = end - start
    keep = (length > 0) & (length <= max_breath) & (end > t0) & (start < t1)
    start, end = start[keep], end[keep]
    hz = 1.0 / (end - start)
    target = RATE_BIN_PX * (t1 - t0) / px
    step = max((s for s in RATE_STEPS if s <= target), default=None)
    if step is None or not len(hz):
        return start, end, hz
    k = np.floor((start + end) / 2 / step).astype(np.int64)
    first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[first, len(k)])
    return k[first] * step, (k[first] + 1) * step, np.add.reduceat(hz, first) / counts

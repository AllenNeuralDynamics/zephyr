"""Traces cut down to what a screen can show (numpy only).

:func:`envelope` keeps, for each of ``px`` equal-width buckets of a time span, the
lowest and highest value in it, so a one-sample spike still shows; with no more samples
in the span than buckets it returns the samples themselves.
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


def means(
    t: np.ndarray, y: np.ndarray, t0: float, t1: float, px: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(t, y)`` of the points at sorted times *t* inside ``[t0, t1]``, cut to at
    most *px*: with more, each non-empty one of *px* equal-width buckets gives the
    mean time and the mean value of its points (for sparse series: a rate per breath).
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    empty = np.empty(0)
    if px < 1 or not t1 >= t0 or not len(t):
        return empty, empty
    rows = _span(t, t0, t1)
    t, y = t[rows], y[rows]
    if len(t) <= px:
        return t.copy(), y.copy()
    width = (t1 - t0) / px
    bucket = np.minimum(((t - t0) / width).astype(np.int64), px - 1)
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    counts = np.diff(np.r_[starts, len(t)])
    return np.add.reduceat(t, starts) / counts, np.add.reduceat(y, starts) / counts

"""What the label editor draws, computed without Qt: the numbers behind the Breathing page.

:class:`zephyr.annotate_events.TuneState` holds the clips and their detectors; this
module turns one clip of it into what the page shows: the raw amplitude track, the
rate and amplitude lines binned to the window, the three distributions for a rate
band, and the event table. The Qt page (:mod:`.breathing`) and the browser app's
server (:mod:`zephyr.app.labels`) both call it, so the two show the same numbers.
"""

import numpy as np
import pandas as pd

from ..annotate_events import POINT_KINDS, Trace
from ..rates import breath_rates

HIST_MAX_HZ = 20.0
"""The instantaneous rate distribution runs from 0 to this; rates above count in its
last bin, and the rate line is cut there."""
RATE_HIST_STEP = 0.5
"""Width (Hz) of the rate distribution's bins."""
INTERVAL_BINS = 40
"""Bins of the inhale-to-exhale and exhale-to-inhale distributions."""
AMPLITUDE_WINDOW_S = 1.0
"""Width of the rolling window whose raw 5th-95th percentile range is the amplitude."""
AMPLITUDE_HZ = 50.0
"""The amplitude track is kept at about this rate."""
SERIES_BINS = 120
"""Bins across the window for the rate and amplitude lines (coarser when zoomed out)."""
MARKER_MAX_WINDOW_S = 60.0
"""Beyond this window the event markers are hidden: there would be thousands."""
MIN_WINDOW_S = 0.5
"""The narrowest window the traces zoom to."""


def binned(t, y, t0: float, width: float, median: bool = False):
    """*y* reduced to its mean (or median) in bins of *width* s from *t0*;
    returns bin centres and values, skipping empty bins."""
    index = np.floor((np.asarray(t) - t0) / width).astype(np.int64)
    grouped = pd.Series(np.asarray(y)).groupby(index)
    values = grouped.median() if median else grouped.mean()
    return t0 + (values.index.to_numpy() + 0.5) * width, values.to_numpy()


def outline(t: np.ndarray, x: np.ndarray, buckets: int):
    """Bucket times with the minimum and maximum of *x* in each (a faithful outline)."""
    size = max(1, len(x) // buckets)
    n = size * (len(x) // size)
    blocks = x[:n].reshape(-1, size)
    return t[:n].reshape(-1, size)[:, size // 2], blocks.min(axis=1), blocks.max(axis=1)


def raw_of(trace: Trace) -> np.ndarray:
    """The unfiltered thermistor of *trace*, else its processed one."""
    return trace.x if trace.raw is None else trace.raw


def amplitude_track(trace: Trace) -> tuple[np.ndarray, np.ndarray]:
    """The raw amplitude over time: the 5th-95th percentile range of the raw trace in
    a rolling :data:`AMPLITUDE_WINDOW_S` window, kept at about :data:`AMPLITUDE_HZ`."""
    raw = raw_of(trace)
    window = max(3, round(AMPLITUDE_WINDOW_S * trace.fs))
    rolling = pd.Series(raw).rolling(window, center=True, min_periods=1)
    amplitude = (rolling.quantile(0.95) - rolling.quantile(0.05)).to_numpy()
    step = max(1, round(trace.fs / AMPLITUDE_HZ))
    return trace.t[::step], amplitude[::step]


def rate_track(onsets: np.ndarray) -> np.ndarray:
    """Each breath's rate (inhale onset to the next), cut at :data:`HIST_MAX_HZ`;
    empty with fewer than two onsets."""
    onsets = np.asarray(onsets, float)
    if len(onsets) < 2:
        return np.empty(0)
    return np.minimum(breath_rates(onsets), HIST_MAX_HZ)


def bin_width(window_s: float) -> float:
    """The width (s) the rate and amplitude lines are binned at for a window: about
    :data:`SERIES_BINS` bins across it, a power of two of seconds (so panning never
    re-bins)."""
    return float(2 ** round(np.log2(max(window_s / SERIES_BINS, 1e-3))))


def rate_series(
    onsets: np.ndarray, rates: np.ndarray, t0: float, width: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """The rate line at bin *width*: ``(x, y, binned)``. Binned (each bin's mean, at
    its centre) once a bin is wider than the median breath; else each breath's rate
    from its onset (``binned`` False: a step from each ``x``)."""
    if not len(rates):
        return np.empty(0), np.empty(0), False
    if width > float(np.median(np.diff(onsets))):
        x, y = binned(onsets[:-1], rates, t0, width)
        return x, y, True
    return np.asarray(onsets[:-1], float), np.asarray(rates, float), False


def amplitude_series(
    t: np.ndarray, amplitude: np.ndarray, t0: float, width: float
) -> tuple[np.ndarray, np.ndarray]:
    """The amplitude line at bin *width*: each bin's median once a bin is wider than
    two samples of the track, else the track itself."""
    if len(amplitude) and width > 2 / AMPLITUDE_HZ:
        return binned(t, amplitude, t0, width, median=True)
    return t, amplitude


def rate_flags(
    onsets: np.ndarray, rates: np.ndarray, band: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """The breaths outside *band* as points on the rate line: each one's middle and
    rate."""
    if not len(rates):
        return np.empty(0), np.empty(0)
    bad = (rates < band[0]) | (rates > band[1])
    return (onsets[:-1] + onsets[1:])[bad] / 2, rates[bad]


def histograms(stats: dict, band: tuple[float, float]) -> dict:
    """The three distributions of a clip's :meth:`TuneState.breath_stats` for *band*.

    ``rate``: bin ``edges`` (0 to :data:`HIST_MAX_HZ` by :data:`RATE_HIST_STEP`),
    ``inside`` and ``outside`` counts (a bin whose centre is in the band counts
    inside), the ``mean`` rate (NaN without breaths). ``ie`` and ``ei`` (inhale to
    exhale, exhale to inhale): ``edges`` (:data:`INTERVAL_BINS` bins up to 1.1 times
    the 99th percentile, at least 0.2 s), ``counts`` and the ``median``; ``edges``
    ``[0, 1]`` with one empty bin and a NaN median when there are none."""
    lo, hi = band
    edges = np.arange(0, HIST_MAX_HZ + RATE_HIST_STEP, RATE_HIST_STEP)
    counts, _ = np.histogram(np.clip(stats["rates"], 0, HIST_MAX_HZ), edges)
    centres = edges[:-1] + RATE_HIST_STEP / 2
    inside = (centres >= lo) & (centres <= hi)
    out = {
        "rate": {
            "edges": edges,
            "inside": np.where(inside, counts, 0),
            "outside": np.where(inside, 0, counts),
            "mean": stats["mean"],
        }
    }
    for key in ("ie", "ei"):
        data = np.asarray(stats[key], float)
        if len(data):
            top = max(0.2, float(np.percentile(data, 99)) * 1.1)
            bins = np.linspace(0, top, INTERVAL_BINS + 1)
            counts, _ = np.histogram(np.clip(data, 0, top), bins)
            out[key] = {
                "edges": bins,
                "counts": counts,
                "median": float(np.median(data)),
            }
        else:
            out[key] = {
                "edges": np.array([0.0, 1.0]),
                "counts": np.array([0]),
                "median": float("nan"),
            }
    return out


def event_table(rows: pd.DataFrame, onsets: np.ndarray, flagged) -> dict:
    """The event list of a clip: every inhale and exhale in time order with its
    ``time``, ``kind``, the breath ``rate`` an inhale starts (NaN for an exhale and
    the last inhale) and whether it is ``flagged`` (an inhale whose breath is out of
    band, :meth:`TuneState.breath_stats`'s ``flagged``)."""
    points = rows[rows["kind"].isin(POINT_KINDS)]
    times = points["time"].to_numpy(float)
    kinds = points["kind"].to_numpy()
    onsets = np.asarray(onsets, float)
    later = np.searchsorted(onsets, times, side="right")
    rate = np.full(len(times), np.nan)
    starts = (kinds == "inhale") & (later < len(onsets))
    rate[starts] = 1 / (onsets[later[starts]] - times[starts])
    bad = set(np.asarray(flagged, float).tolist())
    flags = np.array([k == "inhale" and t in bad for k, t in zip(kinds, times)], bool)
    return {"time": times, "kind": kinds, "rate": rate, "flagged": flags}

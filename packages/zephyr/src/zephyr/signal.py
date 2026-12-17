"""Signal preparation for model targets, independent of scoring."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, find_peaks

CANONICAL_BREATHING_SAMPLING_RATE = 60.0
TIME_COLUMN = "Time"
BREATHING_SIGNAL_COLUMN = "Signal"
LOWPASS_HZ = 40.0
"""Corner of the low-pass every thermistor trace is filtered with."""
TABLE_SUFFIXES = (".parquet", ".csv")
"""The formats a recording's frame timestamps or breathing sensor may be in."""


def csv_header(path: Path) -> list[str]:
    """The column names on the first line of CSV *path*."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle), [])


def _columns(path: Path, suffix: str) -> list[str]:
    if suffix == ".csv":
        return csv_header(path)
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    return [n for n in names if not n.startswith("__index_level_")]


def read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    """The *columns* of a user's table *path* (frame timestamps, breathing sensor),
    in the format its suffix names: ``.parquet``, or ``.csv`` (a header row naming
    the columns, comma-separated, UTF-8; other columns are ignored). A missing
    column, or a CSV cell that is empty or not a number, fails the read."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in TABLE_SUFFIXES:
        raise ValueError(
            f"{path.name}: a table must be .parquet or .csv, not {path.suffix!r}"
        )
    names = _columns(path, suffix)
    absent = [c for c in columns if c not in names]
    if absent:
        raise ValueError(f"{path.name} has no column {absent} (it has {names})")
    if suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    # pyarrow: ~10x faster than the C engine, and its floats are the parquet ones
    frame = pd.read_csv(path, usecols=columns, engine="pyarrow")[columns]
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").astype(np.float64)
        bad = np.flatnonzero(np.isnan(values.to_numpy()))
        if len(bad):  # line 1 is the header
            raise ValueError(
                f"{path.name}: {column} on line {bad[0] + 2} is empty or not a number"
            )
        frame[column] = values
    return frame


def filter_sniff_signal(
    values: np.ndarray, fs: float, highpass_hz: float = 0.2
) -> np.ndarray:
    """Filter raw thermistor samples before resampling the training target (or a
    predicted trace before detecting its events): the 40-Hz low-pass is skipped
    when the signal is sampled too slowly for it."""
    b_hp, a_hp = butter(2, highpass_hz, "highpass", fs=fs)
    filtered = filtfilt(b_hp, a_hp, values)
    if LOWPASS_HZ >= fs / 2:
        return filtered
    b_lp, a_lp = butter(2, LOWPASS_HZ, "lowpass", fs=fs)
    return filtfilt(b_lp, a_lp, filtered)


def detect_inhalation_events(
    signal: np.ndarray,
    fs: float,
    *,
    distance_s: float = 0.05,
    prominence_frac: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Find positive inhale peaks and negative exhale troughs in a clean trace.

    Peaks closer than *distance_s* are suppressed, and a peak must stand
    *prominence_frac* of the whole trace's range above its surroundings.
    """
    distance = max(1, int(fs * distance_s))
    prominence = prominence_frac * float(np.ptp(signal))
    inhale, _ = find_peaks(signal, distance=distance, prominence=prominence)
    exhale, _ = find_peaks(-signal, distance=distance, prominence=prominence)
    return inhale.astype(int), exhale.astype(int)


def trace_events(
    times: np.ndarray, signal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`detect_inhalation_events` on a predicted trace sampled at *times*, at
    the rate of its median step: the DSP peaks and troughs quality control reads."""
    fs = 1.0 / float(np.median(np.diff(times)))
    return detect_inhalation_events(signal, fs)


def resample_uniform(
    thermistor: pd.DataFrame,
    *,
    target_fs: float = CANONICAL_BREATHING_SAMPLING_RATE,
) -> pd.DataFrame:
    """Resample a thermistor signal onto a uniform grid via linear interpolation.

    Used to bring ground-truth (thermistor, rate inferred from timestamps) and
    predicted signals onto a common time base before signal-level comparison.

    Parameters
    ----------
    thermistor:
        Input dataframe as read from a clip's thermistor table.  Must contain
        the columns ``Time`` (seconds, monotonically increasing)
        and ``Signal``.
    target_fs:
        Target sampling rate in Hz.  Default ``CANONICAL_BREATHING_SAMPLING_RATE``
        (the canonical scoring grid).

    Returns
    -------
    pd.DataFrame
        New dataframe with the same two columns, where ``Time`` is a
        uniform grid ``t[0], t[0]+1/target_fs, ...`` spanning the input range
        and ``Signal`` is linearly interpolated onto that grid.
    """
    t = thermistor[TIME_COLUMN].to_numpy(dtype=float)
    v = thermistor[BREATHING_SIGNAL_COLUMN].to_numpy(dtype=float)

    t_uniform = np.arange(t[0], t[-1], 1.0 / target_fs)
    interp_fn = interp1d(
        t, v, kind="linear", bounds_error=False, fill_value="extrapolate"
    )
    return pd.DataFrame(
        {TIME_COLUMN: t_uniform, BREATHING_SIGNAL_COLUMN: interp_fn(t_uniform)}
    )

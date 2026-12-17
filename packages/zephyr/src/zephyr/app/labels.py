"""The Train path's label editor: :class:`TuneState` behind HTTP routes.

One :class:`~zephyr.annotate_events.TuneState` per clip list is kept in memory as the
draft being edited (detectors, marks, reviews, spans, videos added or removed); nothing
is written until ``save``, which writes what :meth:`TuneState.save` writes. A draft without unsaved changes is
read again when its list changes on disk; one with them is ``stale`` and saving it
over the change asks first (``409 list_changed``). The numbers drawn come from
:mod:`.label_view`. Times sent are seconds from the clip's
first sensor sample (``origin``); spans are given and taken the same way.
"""

import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from .. import events, session_selection
from ..annotate_events import (
    METRICS,
    RATE_BAND_HZ,
    TuneState,
    mean_metrics,
    parallel_map,
)
from ..clips import SCAN_EVENTS
from .decimate import envelope
from .files import checked_path
from .label_view import (
    MARKER_MAX_WINDOW_S,
    amplitude_series,
    amplitude_track,
    bin_width,
    event_table,
    histograms,
    rate_flags,
    rate_series,
    rate_track,
    raw_of,
)
from .lists import Lists
from .measure import DEFAULT_PX, MAX_PX, _stamp, key_of
from .state import ApiError, AppState, posix

TRACES_KEPT = 6
"""Clips whose sensor trace a draft keeps in memory (the most recently shown)."""
THRESHOLDS = {
    "window_s": "window (s)",
    "min_span_s": "min include span (s)",
    "max_outside": "max out-of-band frac",
    "max_breaks": "max break frac",
    "outlier_z": "outlier z",
    "min_snr_gap_db": "min SNR gap (dB)",
    "min_amplitude": "min amplitude",
    "artifact_z": "artifact z",
    "artifact_pad_s": "artifact pad (s)",
}
"""The suggestion thresholds the Selection tab offers, with its labels."""
SELECTIONS = (None, "include", "exclude")
SPAN_KINDS = ("exclude", "include")


def _num(value) -> float | None:
    """A number JSON can carry: NaN and infinities become null."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _nums(values) -> list:
    values = np.asarray(values, float)
    if np.isfinite(values).all():
        return values.tolist()
    return [float(v) if math.isfinite(v) else None for v in values]


def detector_schemas() -> list[dict]:
    """Every detector of :data:`zephyr.events.DETECTORS`: its parameters with their
    defaults and bounds (``gt``/``ge``/``lt``/``le``, null when unbounded)."""
    out = []
    for name in sorted(events.DETECTORS):
        model = events.DETECTORS[name][0]
        params = []
        for key, info in model.model_fields.items():
            bounds = {"gt": None, "ge": None, "lt": None, "le": None}
            for rule in info.metadata:
                for bound in bounds:
                    if hasattr(rule, bound):
                        bounds[bound] = float(getattr(rule, bound))
            params.append({"name": key, "default": float(info.default), **bounds})
        doc = (model.__doc__ or "").strip().split("\n\n")[0]
        out.append({"name": name, "doc": " ".join(doc.split()), "params": params})
    return out


def threshold_schemas() -> list[dict]:
    defaults = session_selection.Settings()
    return [
        {"name": key, "label": label, "default": float(getattr(defaults, key))}
        for key, label in THRESHOLDS.items()
    ]


# ---- request bodies -------------------------------------------------------------------


class DetectorBody(BaseModel):
    method: str
    params: dict[str, float] = {}


class BulkDetector(DetectorBody):
    keys: list[str] | None = None
    """The videos to give it; None: every video in use (``all``)."""
    all: bool = False


class Marks(BaseModel):
    keys: list[str] = Field(min_length=1)
    selection: str | None = None
    reviewed: bool | None = None


class SpanBody(BaseModel):
    kind: str = "exclude"
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)


class SpanBounds(BaseModel):
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)


class SpanRef(BaseModel):
    kind: str
    index: int = Field(ge=0)


class SpanRemoval(BaseModel):
    at: float | None = Field(default=None, allow_inf_nan=False)
    """Remove the span (of *kind*, else either) holding this time."""
    kind: str | None = None
    spans: list[SpanRef] = []
    """Remove these spans (by kind and index in start order) as one change."""


class Clear(BaseModel):
    keys: list[str] = []
    unreviewed: bool = False


class Thresholds(BaseModel):
    thresholds: dict[str, float] = {}


class Paths(BaseModel):
    paths: list[str] = Field(min_length=1)


class Keys(BaseModel):
    keys: list[str] = Field(min_length=1)


class SaveBody(BaseModel):
    overwrite: bool = False


# ---- drafts ---------------------------------------------------------------------------


@dataclass
class Draft:
    """A list being labelled: its state, the list's stamp when read or saved, the
    last suggestions, and the amplitude tracks of the traces kept."""

    path: Path
    state: TuneState
    stamp: tuple[int, int] | None
    suggestions: pd.DataFrame | None = None
    shown: OrderedDict = field(default_factory=OrderedDict)
    amplitude: dict = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    work: dict | None = None

    def index(self, key: str) -> int:
        for i, entry in enumerate(self.state.entries):
            if key_of(posix(entry.clip.source)) == key:
                return i
        raise ApiError(404, f"no labelled video {key!r} in this list")

    def trace(self, i: int):
        """Clip *i*'s trace, keeping at most :data:`TRACES_KEPT` in memory."""
        self.shown.pop(i, None)
        self.shown[i] = True
        while len(self.shown) > TRACES_KEPT:
            old, _ = self.shown.popitem(last=False)
            self.state.entries[old].trace = None
            self.amplitude.pop(old, None)
        return self.state.trace(i)

    def amplitude_of(self, i: int):
        trace = self.trace(i)
        cached = self.amplitude.get(i)
        if cached is None or cached[0] is not trace:
            cached = (trace, amplitude_track(trace))
            self.amplitude[i] = cached
        return cached[1]

    def progress(self, text: str, total: int):
        self.work = {"text": text, "done": 0, "total": total}

        def report(done: int, _total: int) -> None:
            if self.work is not None:
                self.work["done"] = done

        return report


class Labels:
    """The drafts of the open project's lists."""

    def __init__(self, state: AppState, lists: Lists) -> None:
        self.app, self.lists = state, lists
        self._guard = threading.Lock()
        self._drafts: dict[Path, Draft] = {}
        self._making: dict[Path, threading.Lock] = {}

    def draft(self, name: str) -> Draft:
        """The list's draft: made the first time, read again when the list changed
        on disk and nothing is unsaved. One request at a time checks, makes and keeps
        a list's draft, so two never each keep their own (losing the other's edits)."""
        path = self.lists.path(name).resolve()
        with self._guard:
            making = self._making.setdefault(path, threading.Lock())
        with making:
            with self._guard:
                draft = self._drafts.get(path)
            if draft is not None:
                with draft.lock:
                    if draft.stamp == _stamp(path) or draft.state.modified:
                        return draft
            try:
                made = TuneState(path)
            except ValueError as exc:
                reason = (
                    "no_sensor" if "no labelled clips" in str(exc) else "invalid_list"
                )
                raise ApiError(400, f"{path.name}: {exc}", reason) from None
            except OSError as exc:
                raise ApiError(400, f"{path.name}: {exc}", "invalid_list") from None
            draft = Draft(path, made, _stamp(path))
            with self._guard:
                self._drafts[path] = draft
            return draft

    def forget(self, path: Path) -> None:
        with self._guard:
            self._drafts.pop(path.resolve(), None)


def video_row(draft: Draft, i: int) -> dict:
    entry = draft.state.entries[i]
    method, changed = draft.state.describe(i)
    clip = entry.clip
    return {
        "key": key_of(posix(clip.source)),
        "name": clip.name,
        "stem": clip.source.stem,
        "group": clip.group,
        "video": None if clip.video is None else posix(clip.video),
        "thermistor": posix(clip.thermistor),
        "method": method,
        "changed": changed,
        "custom": entry.custom,
        "selection": entry.selection,
        "reviewed": entry.reviewed,
        "dirty": entry.dirty,
        "spans": {"exclude": len(entry.excluded), "include": len(entry.included)},
    }


def labels_json(draft: Draft) -> dict:
    """The contract's ``Labels``."""
    state = draft.state
    listed = (
        state.clip_list.events if "events" in state.clip_list.model_fields_set else None
    )
    return {
        "name": draft.path.stem,
        "path": posix(draft.path),
        "modified": state.modified,
        "stale": draft.stamp != _stamp(draft.path),
        "list_events": None
        if listed is None
        else {"method": listed.method, "params": dict(listed.params)},
        "pending_events": state.list_events is not None,
        "default_detector": {
            "method": SCAN_EVENTS.method,
            "params": dict(SCAN_EVENTS.params),
        },
        "band": list(RATE_BAND_HZ),
        "added": len(state.added),
        "removed": len(state.removed),
        "detectors": detector_schemas(),
        "thresholds": threshold_schemas(),
        "videos": [video_row(draft, i) for i in range(len(state.entries))],
        "work": draft.work,
    }


def _band(lo: float, hi: float) -> tuple[float, float]:
    if not 0 <= lo < hi:
        raise ApiError(400, f"band {lo:g}-{hi:g} Hz: give a low edge below the high")
    return float(lo), float(hi)


def _spans(entry, origin: float) -> dict:
    return {
        kind: [[a - origin, b - origin] for a, b in spans]
        for kind, spans in (("exclude", entry.excluded), ("include", entry.included))
    }


def analysis(draft: Draft, i: int, band: tuple[float, float]) -> dict:
    """The contract's ``LabelAnalysis`` of clip *i* for *band*."""
    state = draft.state
    entry = state.entries[i]
    origin = float(draft.trace(i).t[0])
    stats = state.breath_stats(i, band)
    hists = histograms(stats, band)
    table = event_table(state.rows(i), state.times("inhale", i), stats["flagged"])
    method, changed = state.describe(i)
    return {
        "key": key_of(posix(entry.clip.source)),
        "origin": origin,
        "band": list(band),
        "counts": {
            "inhales": stats["inhales"],
            "exhales": stats["exhales"],
            "breaths": len(stats["rates"]),
            "mean_rate": _num(stats["mean"]),
            "outside": stats["outside"],
            "ii_breaks": stats["ii_breaks"],
            "ee_breaks": stats["ee_breaks"],
        },
        "rate_hist": {
            "edges": _nums(hists["rate"]["edges"]),
            "inside": [int(v) for v in hists["rate"]["inside"]],
            "outside": [int(v) for v in hists["rate"]["outside"]],
            "mean": _num(hists["rate"]["mean"]),
        },
        **{
            f"{key}_hist": {
                "edges": _nums(hists[key]["edges"]),
                "counts": [int(v) for v in hists[key]["counts"]],
                "median": _num(hists[key]["median"]),
            }
            for key in ("ie", "ei")
        },
        "events": {
            "t": _nums(table["time"] - origin),
            "kind": table["kind"].tolist(),
            "rate": _nums(table["rate"]),
            "flagged": table["flagged"].tolist(),
        },
        "spans": _spans(entry, origin),
        "detector": {
            "method": method,
            "params": dict(entry.params),
            "custom": entry.custom,
            "changed": changed,
        },
        "selection": entry.selection,
        "reviewed": entry.reviewed,
        "dirty": entry.dirty,
        "can_undo": bool(entry.undo),
        "modified": state.modified,
    }


def label_trace(
    draft: Draft,
    i: int,
    t0: float | None,
    t1: float | None,
    px: int,
    band: tuple[float, float],
) -> dict:
    """The contract's ``LabelTrace`` of clip *i* over ``[t0, t1]`` for *px* pixels."""
    state = draft.state
    trace = draft.trace(i)
    origin = float(trace.t[0])
    t = trace.t - origin
    duration = float(t[-1]) if len(t) else 0.0
    a = 0.0 if t0 is None else max(0.0, float(t0))
    b = duration if t1 is None else min(duration, float(t1))
    if not b > a:
        raise ApiError(400, f"span {a:g} to {b:g} s is empty")
    width = b - a
    raw = raw_of(trace)
    out: dict = {"key": key_of(posix(state.entries[i].clip.source))}
    out |= {"origin": origin, "duration": duration, "fs": float(trace.fs)}
    for name, values in (("raw", raw), ("proc", trace.x)):
        centres, lo, hi = envelope(t, values, a, b, px)
        out[name] = {"t": _nums(centres), "lo": _nums(lo), "hi": _nums(hi)}
    step = bin_width(width)
    onsets = state.times("inhale", i)
    rates = rate_track(onsets)
    x, y, was_binned = rate_series(onsets, rates, origin, step)
    keep = (x - origin >= a - step) & (x - origin <= b + step)
    out["rate"] = {"t": _nums(x[keep] - origin), "hz": _nums(y[keep])}
    out["rate"]["binned"] = was_binned
    out["rate"]["width"] = step
    amp_t, amp = amplitude_series(*draft.amplitude_of(i), origin, step)
    keep = (amp_t - origin >= a - step) & (amp_t - origin <= b + step)
    amp_t, amp = amp_t[keep], amp[keep]
    if len(amp) > 2 * px:  # never more than the screen holds
        amp_t, amp = amp_t[:: len(amp) // px], amp[:: len(amp) // px]
    out["amplitude"] = {"t": _nums(amp_t - origin), "v": _nums(amp)}
    fx, fy = rate_flags(onsets, rates, band)
    keep = (fx - origin >= a) & (fx - origin <= b)
    out["rate_flags"] = {"t": _nums(fx[keep] - origin), "hz": _nums(fy[keep])}
    stats = state.breath_stats(i, band)
    flagged = np.asarray(stats["flagged"], float)
    flagged = flagged[(flagged - origin >= a) & (flagged - origin <= b)]
    out["flagged"] = {
        "t": _nums(flagged - origin),
        "proc": _nums(np.interp(flagged, trace.t, trace.x)),
    }
    out["markers"] = width <= MARKER_MAX_WINDOW_S
    for kind in ("inhale", "exhale"):
        times = state.times(kind, i)
        times = times[(times - origin >= a) & (times - origin <= b)]
        out[kind] = (
            {
                "t": _nums(times - origin),
                "raw": _nums(np.interp(times, trace.t, raw)),
                "proc": _nums(np.interp(times, trace.t, trace.x)),
            }
            if out["markers"]
            else None
        )
    out["spans"] = _spans(state.entries[i], origin)
    return out


def labels_router(state: AppState, lists: Lists) -> APIRouter:
    """The ``/train/lists/{name}/labels`` routes."""
    router = APIRouter(prefix="/train/lists/{name}/labels")
    labels = Labels(state, lists)

    def keys_to(draft: Draft, keys: list[str]) -> list[int]:
        return sorted({draft.index(k) for k in keys})

    def bulk(draft: Draft, text: str, total: int, act):
        """Run *act(progress)* (a long, in-process step) with its progress readable
        at ``/work``; how long it took, in seconds."""
        started = time.perf_counter()
        report = draft.progress(text, total)
        try:
            act(report)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        finally:
            draft.work = None
        return time.perf_counter() - started

    @router.get("")
    def get_labels(name: str) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            return labels_json(draft)

    @router.get("/work")
    def get_work(name: str) -> dict | None:
        path = lists.path(name).resolve()
        found = labels._drafts.get(path)
        return None if found is None else found.work

    @router.get("/videos/{key}/trace")
    def get_trace(
        name: str,
        key: str,
        t0: float | None = None,
        t1: float | None = None,
        px: int = Query(DEFAULT_PX, ge=1, le=MAX_PX),
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            return label_trace(
                draft, draft.index(key), t0, t1, px, _band(band_lo, band_hi)
            )

    @router.get("/videos/{key}/analysis")
    def get_analysis(
        name: str,
        key: str,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            return analysis(draft, draft.index(key), _band(band_lo, band_hi))

    @router.put("/videos/{key}/detector")
    def apply_one(
        name: str,
        key: str,
        body: DetectorBody,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        """Apply to this clip: its detector and parameters, run at once."""
        draft = labels.draft(name)
        band = _band(band_lo, band_hi)
        with draft.lock:
            i = draft.index(key)
            started = time.perf_counter()
            try:
                draft.state.apply([i], body.method, body.params)
            except ValueError as exc:
                raise ApiError(400, f"bad parameters: {exc}", "bad_params") from None
            out = analysis(draft, i, band)
            out["took_ms"] = round(1000 * (time.perf_counter() - started), 1)
            return out

    @router.post("/detector")
    def apply_many(name: str, body: BulkDetector) -> dict:
        """Apply to selected (*keys*) or to all in use (*all*)."""
        draft = labels.draft(name)
        with draft.lock:
            if body.all:
                indices = draft.state.accepted()
            elif body.keys:
                indices = keys_to(draft, body.keys)
            else:
                raise ApiError(400, "give keys or all")
            try:
                events.detector_params(body.method, body.params)
            except ValueError as exc:
                raise ApiError(400, f"bad parameters: {exc}", "bad_params") from None
            took = bulk(
                draft,
                f"Applying {body.method} to {len(indices)} video(s)",
                len(indices),
                lambda report: draft.state.apply(
                    indices, body.method, body.params, report
                ),
            )
            state.log.add(
                "app",
                f"Gave {len(indices)} video(s) of {draft.path.name} {body.method} "
                f"({took:.1f} s)",
            )
            return labels_json(draft)

    @router.post("/auto")
    def auto(name: str) -> dict:
        """The default detector for all, as the list's ``[events]`` (on Save)."""
        draft = labels.draft(name)
        with draft.lock:
            total = len(draft.state.entries)
            took = bulk(
                draft,
                f"Giving {total} video(s) the default detector",
                total,
                draft.state.auto,
            )
            state.log.add(
                "app",
                f"Gave every video of {draft.path.name} {SCAN_EVENTS.method} "
                f"({took:.1f} s)",
            )
            return labels_json(draft)

    @router.post("/marks")
    def marks(name: str, body: Marks) -> dict:
        given = body.model_fields_set
        if not given & {"selection", "reviewed"}:
            raise ApiError(400, "give selection or reviewed")
        if "selection" in given and body.selection not in SELECTIONS:
            raise ApiError(400, "selection: null, include or exclude")
        draft = labels.draft(name)
        with draft.lock:
            indices = keys_to(draft, body.keys)
            if "selection" in given:
                try:
                    draft.state.set_selection(indices, body.selection)
                except ValueError as exc:
                    raise ApiError(400, f"not changed: {exc}") from None
            if body.reviewed is not None:
                draft.state.set_reviewed(indices, body.reviewed)
            return labels_json(draft)

    def span_change(name: str, key: str, band: tuple[float, float], act) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            i = draft.index(key)
            origin = float(draft.trace(i).t[0])
            try:
                act(draft.state, i, origin)
            except (ValueError, IndexError) as exc:
                raise ApiError(400, f"span not changed: {exc}") from None
            return analysis(draft, i, band)

    def kind_of(kind: str | None) -> str | None:
        if kind is not None and kind not in SPAN_KINDS:
            raise ApiError(400, "kind: exclude or include")
        return kind

    @router.post("/videos/{key}/spans")
    def add_span(
        name: str,
        key: str,
        body: SpanBody,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        kind = kind_of(body.kind)
        return span_change(
            name,
            key,
            _band(band_lo, band_hi),
            lambda s, i, o: s.exclude(body.start + o, body.end + o, i, kind),
        )

    @router.put("/videos/{key}/spans/{kind}/{index}")
    def move_span(
        name: str,
        key: str,
        kind: str,
        index: int,
        body: SpanBounds,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        kind_of(kind)

        def act(s: TuneState, i: int, o: float) -> None:
            if not 0 <= index < len(s.spans(i, kind)):
                raise ValueError(f"no {kind} span {index}")
            s.update_span(index, body.start + o, body.end + o, i, kind)

        return span_change(name, key, _band(band_lo, band_hi), act)

    @router.post("/videos/{key}/spans/remove")
    def remove_spans(
        name: str,
        key: str,
        body: SpanRemoval,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        kind_of(body.kind)
        for ref in body.spans:
            kind_of(ref.kind)
        if (body.at is None) == (not body.spans):
            raise ApiError(400, "give at or spans")

        def act(s: TuneState, i: int, o: float) -> None:
            if body.at is not None:
                s.delete_span(body.at + o, i, body.kind)
                return
            for kind in SPAN_KINDS:
                picked = [r.index for r in body.spans if r.kind == kind]
                if picked:
                    s.remove_spans(picked, i, kind)

        return span_change(name, key, _band(band_lo, band_hi), act)

    @router.post("/videos/{key}/spans/undo")
    def undo(
        name: str,
        key: str,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        return span_change(
            name, key, _band(band_lo, band_hi), lambda s, i, o: s.undo_span(i)
        )

    @router.post("/spans/clear")
    def clear(name: str, body: Clear) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            if body.unreviewed:
                indices = [
                    i for i, e in enumerate(draft.state.entries) if not e.reviewed
                ]
            else:
                indices = keys_to(draft, body.keys)
            if not indices:
                raise ApiError(400, "no videos to clear")
            cleared = draft.state.clear_spans(indices)
            state.log.add(
                "app", f"Cleared the spans of {cleared} video(s) of {draft.path.name}"
            )
            return labels_json(draft) | {"cleared": cleared}

    @router.get("/metrics")
    def metrics(
        name: str,
        band_lo: float = RATE_BAND_HZ[0],
        band_hi: float = RATE_BAND_HZ[1],
    ) -> dict:
        """The Methods tab's table: each video's numbers and their mean over the
        videos in use."""
        band = _band(band_lo, band_hi)
        draft = labels.draft(name)
        with draft.lock:
            n = len(draft.state.entries)
            rows: list[dict] = []

            def compute(report) -> None:
                rows[:] = parallel_map(
                    lambda i: draft.state.clip_metrics(i, band), range(n), report
                )

            took = bulk(draft, "Computing metrics for every video", n, compute)
            used = [rows[i] for i in draft.state.accepted()]
            mean = mean_metrics(used) if used else dict.fromkeys(METRICS, np.nan)
            return {
                "metrics": list(METRICS),
                "rows": [
                    {"key": video_row(draft, i)["key"]}
                    | {k: _num(r[k]) for k in METRICS}
                    for i, r in enumerate(rows)
                ],
                "mean": {k: _num(mean[k]) for k in METRICS},
                "used": len(used),
                "excluded": n - len(used),
                "took_s": round(took, 2),
            }

    def suggestions_json(draft: Draft) -> dict:
        table = draft.suggestions
        rows = []
        for i, entry in enumerate(draft.state.entries):
            row = table.iloc[i]
            rows.append(
                {
                    "key": key_of(posix(entry.clip.source)),
                    "current": entry.selection,
                    "reviewed": entry.reviewed,
                    "suggested": row["suggested"],
                    "snr_db": _num(row["snr_db"]),
                    "consistency_z": _num(row["consistency_z"]),
                    "good_frac": _num(row["good_frac"]),
                    "artifacts": int(row["artifacts"]),
                    "accepted_s": _num(row["accepted_s"]),
                    "include_spans": len(row["included"]),
                    "reason": row["reason"],
                }
            )
        counts = table["suggested"].value_counts().to_dict()
        return {
            "rows": rows,
            "snr_threshold": _num(table.attrs.get("snr_threshold")),
            "include": int(counts.get("include", 0)),
            "exclude": int(counts.get("exclude", 0)),
        }

    @router.post("/suggestions")
    def suggest(name: str, body: Thresholds) -> dict:
        unknown = set(body.thresholds) - set(THRESHOLDS)
        if unknown:
            raise ApiError(400, f"no threshold {', '.join(sorted(unknown))}")
        try:
            settings = session_selection.Settings(**body.thresholds)
        except (TypeError, ValueError) as exc:
            raise ApiError(400, f"bad threshold: {exc}") from None
        draft = labels.draft(name)
        with draft.lock:
            n = len(draft.state.entries)
            found: dict = {}

            def compute(report) -> None:
                found["table"] = session_selection.assess(draft.state, settings, report)

            took = bulk(draft, "Scoring every video in rolling windows", n, compute)
            draft.suggestions = found["table"]
            out = suggestions_json(draft)
            state.log.add(
                "app",
                f"Suggested for {draft.path.name}: include {out['include']}, "
                f"exclude {out['exclude']} ({took:.1f} s)",
            )
            return out | {"took_s": round(took, 2)}

    @router.get("/suggestions")
    def last_suggestions(name: str) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            if draft.suggestions is None or len(draft.suggestions) != len(
                draft.state.entries
            ):
                raise ApiError(404, "run the suggestions first", "no_suggestions")
            return suggestions_json(draft)

    @router.post("/suggestions/apply")
    def apply_suggestions(name: str) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            table = draft.suggestions
            if table is None or len(table) != len(draft.state.entries):
                raise ApiError(400, "run the suggestions first", "no_suggestions")
            try:
                changed = session_selection.apply(draft.state, table)
            except ValueError as exc:
                raise ApiError(400, f"not applied: {exc}") from None
            state.log.add(
                "app",
                f"Applied the suggestions to {changed} unreviewed video(s) of "
                f"{draft.path.name}",
            )
            return labels_json(draft) | {"changed": changed}

    @router.post("/videos")
    def add_videos(name: str, body: Paths) -> dict:
        paths = [checked_path(p, "video") for p in body.paths]
        draft = labels.draft(name)
        with draft.lock:
            try:
                added = draft.state.add_videos(paths)
            except (ValueError, OSError) as exc:
                raise ApiError(400, f"cannot add videos: {exc}") from None
            return labels_json(draft) | {"added_now": len(added)}

    @router.post("/videos/remove")
    def remove_videos(name: str, body: Keys) -> dict:
        draft = labels.draft(name)
        with draft.lock:
            indices = keys_to(draft, body.keys)
            try:
                draft.state.remove(indices)
            except ValueError as exc:
                raise ApiError(400, f"cannot remove: {exc}") from None
            draft.shown.clear()
            draft.amplitude.clear()
            draft.suggestions = None
            return labels_json(draft)

    @router.post("/save")
    def save(name: str, body: SaveBody) -> dict:
        """Write the marks, spans, detectors and videos into the list
        (:meth:`TuneState.save`); over a change made on disk since it was read only with
        *overwrite*."""
        draft = labels.draft(name)
        with draft.lock, lists.lock(draft.path):
            current = _stamp(draft.path)
            forced = current != draft.stamp
            if forced and not body.overwrite:
                raise ApiError(
                    409,
                    f"{draft.path.name} changed on disk since the editor read it",
                    "list_changed",
                )
            try:
                chosen = draft.state.save()
            except (ValueError, OSError) as exc:
                raise ApiError(400, f"cannot save: {exc}") from None
            draft.stamp = _stamp(draft.path)
            lists.forget(draft.path)
            state.log.add(
                "app",
                f"Saved the labels of {draft.path.name}: {chosen} video(s) with a "
                "detector of their own"
                + (" (over a change on disk)" if forced else ""),
            )
            return labels_json(draft) | {"saved": chosen}

    @router.post("/reload")
    def reload(name: str) -> dict:
        """Drop the unsaved changes: the list as saved on disk."""
        labels.forget(lists.path(name))
        draft = labels.draft(name)
        with draft.lock:
            return labels_json(draft)

    return router

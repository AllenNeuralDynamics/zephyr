"""The Measure path's routes: sets of videos, their crops, predictions and review.

A set is ``predictions/<name>/videos.toml`` (``clips scan --checkpoint``), its folder
``predict --out``. Crops are edited here (one
:class:`~zephyr.annotate.BoxState` per set, under a lock; every change saved to the
list); ``crops.json`` beside it, the app's own file, keeps the set's checkpoint and
which crops Auto placed. Torch only once a route needs it.
"""

import base64
import binascii
import csv
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import tomllib
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np
import pandas as pd
import tomlkit
from fastapi import APIRouter, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from .. import features
from ..annotate import (
    BoxState,
    Recording,
    downsample,
    frame_path,
    load_recording_frames,
    open_state,
    recordings_of,
    save_boxes,
)
from ..clips import EACH_VIDEO, checkpoint_recipe, update_clip_list
from ..config import ClipList, Derive, canonical
from ..signal import TIME_COLUMN, trace_events
from .command import Job
from .decimate import envelope, rate_bins
from .files import checked_path, recording_files
from .mp4 import fragments
from .project import Project, cache_need, preview_scan
from .state import PREDICTION_SUFFIX, VIDEO_LIST, ApiError, AppState, posix

NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$")
"""A set's name: its folder under ``predictions/``."""
DEVICES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{port}{k}" for port in ("COM", "LPT") for k in range(1, 10)
}
"""Names Windows keeps for devices, whatever follows a dot."""
CROPS = "crops.json"
QC_SUFFIX = ".qc.json"
"""A video's quality-control report (``quality_control.report.REPORT``)."""
SETTINGS = "predictions.json"
"""A predictions folder's record (``zephyr.predict.SETTINGS``)."""
GOOD_F1 = 0.9
"""The default split of the reference's windows (``quality.GOOD_F1``)."""
DEFAULT_GLOB = "*.mp4"
DEFAULT_PX = 1200
MAX_PX = 20_000
CACHED = 8
"""Prediction tables, cache entries, lists and probed videos kept in memory for the
review routes."""
CLOCK_POINTS = 2_000
"""Points of a video's clock (trace time to frame) at most."""
VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}
"""What ``media`` says each video is (``mimetypes`` lacks some on Windows)."""
NOTE = re.compile(r"^# For predicting with (.+?)(?:: every box must be \d+x\d+)?\.$")
"""The comment ``clips scan --checkpoint`` writes at the top of its list."""
SCAN = Derive(pattern=EACH_VIDEO, thermistor="{stem}.thermistor.parquet")
"""The naming ``clips scan --checkpoint`` lists videos with (each its own group, the
default timestamps; the thermistor is never read)."""
DEFAULT_TIMESTAMPS = Derive().timestamps
"""The timestamps file of a video unless a set is made with another pattern (``clips
scan --timestamps``)."""
DEVICE = r"^(cpu|mps|cuda(:\d{1,2})?)$"
"""What ``predict --device`` may be given from the app."""
MAX_LIST = 8 * 1024 * 1024
"""The longest clip list the editor saves, in characters."""


# ---- names and keys -------------------------------------------------------------------


def recorded_checkpoint(folder: Path) -> str | None:
    """The network of the set in *folder*: from ``crops.json``, else its predictions'
    record, else the note ``clips scan --checkpoint`` left in the list."""
    found = None
    try:
        meta = json.loads((folder / CROPS).read_text(encoding="utf-8"))
        found = meta.get("checkpoint") if isinstance(meta, dict) else None
    except (OSError, ValueError):
        pass
    if not found:
        try:
            found = json.loads((folder / SETTINGS).read_text())["checkpoint"]
        except (OSError, ValueError, KeyError, TypeError):
            found = None
    listed = folder / VIDEO_LIST
    if not found and listed.is_file():
        for line in listed.read_text(encoding="utf-8").splitlines()[:5]:
            if match := NOTE.match(line.strip()):
                found = match.group(1)
                break
    return found if isinstance(found, str) and found else None


def key_of(recording: str) -> str:
    """A recording's id as the API names it: URL-safe base64, no padding."""
    return base64.urlsafe_b64encode(recording.encode("utf-8")).decode().rstrip("=")


def recording_of(key: str) -> str:
    """The recording id of an API *key* (404 when it is not one)."""
    try:
        padded = key + "=" * (-len(key) % 4)
        return base64.b64decode(padded, altchars=b"-_", validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise ApiError(404, f"no video {key!r}") from None


def plain_name(name: str, what: str) -> str:
    """*name* as a file or folder's (:data:`NAME`, no :data:`DEVICES`), else a 400
    about the *what* (``"set name"``, ``"list name"``)."""
    if not NAME.match(name):
        raise ApiError(
            400,
            f"{what} {name!r}: 1 to 64 letters, digits, '.', '_' or '-', "
            "starting and ending with a letter or digit",
        )
    if name.split(".", 1)[0].upper() in DEVICES:
        raise ApiError(400, f"{what} {name!r} is a name Windows keeps for a device")
    return name


def set_name(name: str) -> str:
    return plain_name(name, "set name")


def checked_glob(glob: str) -> str:
    """A video pattern inside the folder: relative, no ``..``."""
    parts = {*PurePosixPath(glob).parts, *PureWindowsPath(glob).parts}
    if not glob or ".." in parts or PureWindowsPath(glob).anchor or glob[0] in "/\\":
        raise ApiError(400, f"glob {glob!r} must be a pattern inside the folder")
    return glob


def scan_rule(timestamps: str) -> Derive:
    """:data:`SCAN` with *timestamps* as its timestamps template: a file inside each
    video's folder, over ``{stem}`` (and ``{group}``, the whole stem here)."""
    if timestamps == DEFAULT_TIMESTAMPS:
        return SCAN
    parts = {*PurePosixPath(timestamps).parts, *PureWindowsPath(timestamps).parts}
    if (
        not timestamps.strip()
        or ".." in parts
        or PureWindowsPath(timestamps).anchor
        or timestamps[0] in "/\\-"
    ):
        raise ApiError(
            400, f"timestamps {timestamps!r} must name a file inside the video's folder"
        )
    try:
        return Derive(
            pattern=SCAN.pattern, timestamps=timestamps, thermistor=SCAN.thermistor
        )
    except ValidationError as exc:
        why = "; ".join(e["msg"] for e in exc.errors())
        raise ApiError(400, f"timestamps {timestamps!r}: {why}") from None


def list_version(data: bytes) -> str:
    """What the editor read of a clip list: the SHA-256 of its bytes."""
    return hashlib.sha256(data).hexdigest()


def checked_stem(stem: str) -> str:
    if not stem or stem in (".", "..") or any(c in stem for c in "/\\:\0"):
        raise ApiError(400, f"video {stem!r} is not a file name")
    return stem


def _finite(values) -> list:
    """Numbers as JSON can carry them: NaN and infinities become null."""
    values = np.asarray(values, float)
    if np.isfinite(values).all():
        return values.tolist()
    return [float(v) if math.isfinite(v) else None for v in values]


def _dsp(time: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The times of the trace's DSP peaks and troughs, found as quality control finds
    them (:func:`zephyr.signal.trace_events`); empty when they cannot be (too short,
    a gap in the clock, a non-finite value)."""
    empty = np.empty(0)
    if len(time) < 3 or not np.isfinite(signal).all():
        return empty, empty
    if not np.median(np.diff(time)) > 0:
        return empty, empty
    try:
        peaks, troughs = trace_events(time, signal)
    except ValueError:
        return empty, empty
    return time[peaks], time[troughs]


def _within(times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    return times[(times >= t0) & (times <= t1)]


def _number(value) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def beyond(
    value: float | None, good: tuple[float, float] | None, better: str | None
) -> bool:
    """Whether a window's *value* lies beyond the *good* range on its worse side.

    *better* is the measure's direction (``MEASURES``' third item): ``"higher"`` counts
    a value below the range, ``"lower"`` one above it, ``None`` (a description) none.
    """
    if good is None or value is None:
        return False
    if better == "higher":
        return value < good[0]
    if better == "lower":
        return value > good[1]
    return False


def _png(image: np.ndarray) -> Response:
    if image.ndim == 3:  # frames are cached gray; anything else is shown so
        image = image.mean(axis=2)
    ok, data = cv2.imencode(".png", np.clip(image, 0, 255).astype(np.uint8))
    if not ok:
        raise ApiError(500, "could not encode the frame")
    return Response(data.tobytes(), media_type="image/png")


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


TAIL = 4096
"""Bytes read from the end of a CSV for its last row (:func:`table_span`)."""


def _parquet_span(path: Path, column: str) -> float | None:
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    index = meta.schema.names.index(column)
    stats = [
        meta.row_group(g).column(index).statistics for g in range(meta.num_row_groups)
    ]
    if not stats or not all(s is not None and s.has_min_max for s in stats):
        return None
    return float(max(s.max for s in stats) - min(s.min for s in stats))


def _csv_span(path: Path, column: str) -> float | None:
    with open(path, "rb") as handle:
        header, first = handle.readline(), handle.readline()
        end = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, end - TAIL))
        tail = [line for line in handle.read().splitlines() if line.strip()]
    if end > TAIL and len(tail) < 2:  # the last row may be cut: not cheap here
        return None
    index = next(csv.reader([header.decode("utf-8-sig")])).index(column)

    def value(line: bytes) -> float:
        return float(next(csv.reader([line.decode("utf-8")]))[index])

    return value(tail[-1]) - value(first)


def table_span(path: Path | None, column: str) -> float | None:
    """Seconds from the first to the last value of *column* in the table *path*: a
    parquet file's footer statistics alone, or a CSV's first and last rows (no
    column is read whole); None without the file or those values."""
    if path is None or not path.is_file():
        return None
    try:
        if path.suffix.lower() == ".csv":
            return _csv_span(path, column)
        return _parquet_span(path, column)
    except (OSError, ValueError, TypeError, IndexError, StopIteration):
        return None


def _threshold(folder: Path) -> float | None:
    """The onset threshold the folder's inhales were found at, if it says."""
    try:
        recorded = json.loads((folder / SETTINGS).read_text()).get("head_threshold")
    except (OSError, ValueError, AttributeError):
        return None
    return recorded.get("value") if isinstance(recorded, dict) else None


# ---- request bodies -------------------------------------------------------------------


class PreviewBody(BaseModel):
    folder: str
    glob: str = DEFAULT_GLOB
    timestamps: str = DEFAULT_TIMESTAMPS
    """Each video's timestamps file (``clips scan --timestamps``)."""


class NewSet(BaseModel):
    name: str
    folder: str
    glob: str = DEFAULT_GLOB
    timestamps: str = DEFAULT_TIMESTAMPS
    """Each video's timestamps file: another than the default is passed as ``clips
    scan --timestamps`` unless a frame rate is given."""
    checkpoint: str
    frame_rate: float | None = Field(default=None, allow_inf_nan=False)
    replace: bool = False


class CopyPlan(BaseModel):
    checkpoint: str
    """The network the new set is for."""


class CopySet(CopyPlan):
    name: str
    """The new set's name: a folder of ``predictions/`` that does not exist yet."""


class ListText(BaseModel):
    """A set's clip list as the editor saves it."""

    text: str = Field(max_length=MAX_LIST)
    version: str
    """The :func:`list_version` it was read at."""
    overwrite: bool = False
    """Save even though the file changed on disk since it was read."""


class NewVideos(BaseModel):
    paths: list[str]
    frame_rate: float | None = Field(default=None, allow_inf_nan=False)


class OneClip(BaseModel):
    """Add data: one recording by its files, every field written explicitly."""

    video: str
    timestamps: str | None = None
    """Its frame timestamps (``Time``), parquet or CSV; or else *frame_rate*."""
    frame_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """Frames per second the user confirmed, in place of a timestamps file."""


def checked_table(value: str, what: str, columns: list[str]) -> Path:
    """A client's path to a table (parquet or CSV) holding *columns*, read with
    :func:`zephyr.signal.read_table`, or the ``4xx`` saying why not."""
    from ..signal import read_table

    path = checked_path(value, what)
    if not path.is_file():
        raise ApiError(404, f"no {what} file {path.as_posix()}")
    try:
        read_table(path, columns)
    except (OSError, ValueError) as exc:
        raise ApiError(400, f"{what}: {exc}", "bad_table") from None
    return path


def checked_one_clip(
    body: OneClip, clip_list: ClipList, where: str
) -> tuple[Path, Path | None, float | None]:
    """The video, timestamps and frame rate of an Add data request: a video file not
    in *clip_list* already (by :func:`canonical`), and its timestamps file or a frame
    rate, exactly one of them (a rate is never guessed)."""
    video = checked_path(body.video, "video")
    if not video.is_file():
        raise ApiError(404, f"no video file {video.as_posix()}")
    listed = {
        canonical(c.video.resolve())
        for c in clip_list.resolve(include_excluded=True)
        if c.video is not None
    }
    if canonical(video.resolve()) in listed:
        raise ApiError(400, f"{video.name} is in {where} already", "listed")
    if body.timestamps is not None and body.frame_rate is not None:
        raise ApiError(400, "give a timestamps file or a frame rate, not both")
    if body.timestamps is None and body.frame_rate is None:
        raise ApiError(
            400,
            f"{video.name}: give its timestamps file or its frames per second",
            "no_timestamps",
            videos=[video.name],
        )
    stamps = None
    if body.timestamps is not None:
        stamps = checked_table(body.timestamps, "timestamps", [TIME_COLUMN])
    return video.resolve(), stamps, body.frame_rate


class Keys(BaseModel):
    keys: list[str] = Field(min_length=1, max_length=100_000)
    """Videos of the set by their API key."""


class VideoSettings(Keys):
    """What a video of a set has of its own; a field left out is unchanged."""

    input_scale: float | None = Field(default=None, ge=0.05, le=16, allow_inf_nan=False)
    """The video on this many times the list's frame (``Clip.frame``, 0.05 to
    16): the crop keeps its pixels, so it covers less of the image."""
    frame_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """``Clip.frame_rate`` in place of its timestamps; null takes it off."""


class Centre(BaseModel):
    cx: float = Field(allow_inf_nan=False)
    cy: float = Field(allow_inf_nan=False)


class PredictBody(BaseModel):
    quality: bool = True
    keep_frames: bool = True
    restart: bool | None = None
    confirm_cache: bool = False
    head_threshold: float | None = Field(default=None, gt=0, lt=1, allow_inf_nan=False)
    """``predict --head-threshold``: inside (0, 1), as ``evaluate.head_threshold`` and
    ``TrainParams.head_thresholds`` require; None: the checkpoint's own."""
    device: str | None = Field(default=None, pattern=DEVICE)
    """``predict --device``; None: the command's default (CUDA when there is one)."""


# ---- the sets -------------------------------------------------------------------------


@dataclass
class Opened:
    """A set's crops being edited: its state, the list as it was read or last
    written (to see a change made elsewhere), and the cached frames."""

    state: BoxState
    stamp: tuple[int, int] | None
    checkpoint: Path
    frames: dict[str, list[np.ndarray]] = field(default_factory=dict)


@dataclass(frozen=True)
class SetFiles:
    name: str
    folder: Path

    @property
    def list(self) -> Path:
        return self.folder / VIDEO_LIST

    @property
    def crops(self) -> Path:
        return self.folder / CROPS

    def prediction(self, stem: str) -> Path:
        return self.folder / f"{checked_stem(stem)}{PREDICTION_SUFFIX}"


class Sets:
    """Every set of the open project: a lock and the open crops per set, and small
    caches for the review routes."""

    def __init__(self, state: AppState) -> None:
        self.app = state
        self._guard = threading.Lock()
        self._locks: dict[Path, threading.Lock] = {}
        self._opened: dict[Path, Opened] = {}
        self._tables: OrderedDict = OrderedDict()
        self._entries: OrderedDict = OrderedDict()
        self._videos: OrderedDict = OrderedDict()
        self._probes: OrderedDict = OrderedDict()
        self._fragments: OrderedDict = OrderedDict()
        self._quality: OrderedDict = OrderedDict()
        self._spans: OrderedDict = OrderedDict()

    @property
    def project(self) -> Project:
        if self.app.project is None:
            raise ApiError(400, "open a project first", "no_project")
        return self.app.project

    def files(self, name: str, *, listed: bool = True) -> SetFiles:
        """The set *name*; with *listed* a 404 unless its list exists."""
        files = SetFiles(set_name(name), self.project.predictions_dir / name)
        if listed and not files.list.is_file():
            raise ApiError(404, f"no set {name!r} in predictions/")
        if not listed and not files.folder.is_dir():
            raise ApiError(404, f"no set {name!r} in predictions/")
        return files

    def lock(self, files: SetFiles) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(files.list.resolve(), threading.Lock())

    # ---- crops.json ------------------------------------------------------------------

    def meta(self, files: SetFiles) -> dict:
        try:
            data = json.loads(files.crops.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def write_meta(self, files: SetFiles, meta: dict) -> None:
        files.folder.mkdir(parents=True, exist_ok=True)
        part = files.crops.with_name(CROPS + ".part")
        part.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        part.replace(files.crops)

    def checkpoint(self, files: SetFiles) -> Path:
        """The set's network (:func:`recorded_checkpoint`), else a 400."""
        found = recorded_checkpoint(files.folder)
        if not found:
            raise ApiError(
                400,
                f"predictions/{files.name} does not say which checkpoint it is for: "
                "make it again",
                "no_checkpoint",
            )
        return Path(found)

    # ---- the crops -------------------------------------------------------------------

    def opened(self, files: SetFiles) -> Opened:
        """The set's crops (call under its lock), read again when the list changed
        on disk or names another checkpoint."""
        checkpoint = self.checkpoint(files)
        stamp = _stamp(files.list)
        cached = self._opened.get(files.list)
        if cached and cached.stamp == stamp and cached.checkpoint == checkpoint:
            return cached
        try:
            state = open_state(
                files.list, self.project.frames_dir, remote=True, checkpoint=checkpoint
            )
        except (SystemExit, ValueError, OSError) as exc:
            raise ApiError(
                400,
                f"cannot place the crops of predictions/{files.name}: {exc}",
                "not_prepared",
            ) from None
        marks = self.meta(files).get("crops") or {}
        for key, mark in marks.items():  # Auto's, while the list keeps its box
            if (
                isinstance(mark, dict)
                and state.is_placed(key)
                and list(state.boxes[key]) == mark.get("box")
                and isinstance(mark.get("score"), int | float)
            ):
                state.matched[key] = float(mark["score"])
        own = self.meta(files).get("own_frames") or {}
        for recording in state.recordings:  # placed on a frame of its own
            mark, video = own.get(recording.key), recording.clips[0].video
            if (
                isinstance(mark, dict)
                and video in state.frames
                and list(state.frames[video]) == mark.get("frame")
                and list(state.overrides.get(video, ())) == mark.get("box")
            ):
                state.placed.add(recording.key)
        opened = Opened(state, stamp, checkpoint)
        self._opened[files.list] = opened
        return opened

    def forget(self, files: SetFiles) -> None:
        """Drop the set's open crops (its list is about to be made again)."""
        self._opened.pop(files.list, None)

    def save(self, files: SetFiles, opened: Opened) -> None:
        """Write the crops to the list, and to ``crops.json`` Auto's marks and which
        crops on a frame of their own were placed (the list keeps such a box placed
        or not, so it cannot say)."""
        state = opened.state
        save_boxes(files.list, state)
        opened.stamp = _stamp(files.list)
        meta = self.meta(files)
        meta["checkpoint"] = posix(opened.checkpoint)
        meta["crops"] = {
            key: {"by": "auto", "score": score, "box": list(state.boxes[key])}
            for key, score in state.matched.items()
            if state.is_placed(key)
        }
        meta["own_frames"] = {
            r.key: {
                "frame": list(state.frames[r.clips[0].video]),
                "box": list(state.overrides[r.clips[0].video]),
            }
            for r in state.recordings
            if state.is_placed(r.key)
            and r.clips[0].video in state.frames
            and r.clips[0].video in state.overrides
        }
        self.write_meta(files, meta)

    def recording(self, opened: Opened, key: str) -> Recording:
        wanted = recording_of(key)
        for recording in opened.state.recordings:
            if recording.key == wanted:
                return recording
        raise ApiError(404, f"no video {key!r} in this set")

    def frames(self, opened: Opened, recording: Recording) -> list[np.ndarray]:
        if recording.key not in opened.frames:
            opened.frames[recording.key] = load_recording_frames(
                recording, self.project.frames_dir
            )
        return opened.frames[recording.key]

    def span(self, path: Path | None, column: str) -> float | None:
        """:func:`table_span`, cached while the file is unchanged."""
        stamp = None if path is None else _stamp(path)
        if stamp is None:
            return None
        key = (path, column, stamp)
        if key in self._spans:
            return self._spans[key]
        return self._remember(self._spans, key, table_span(path, column))

    def row(self, files: SetFiles, opened: Opened, recording: Recording) -> dict:
        """The contract's ``VideoRow``."""
        state, key = opened.state, recording.key
        clip = recording.clips[0]
        stem = clip.video.stem
        placed = state.is_placed(key)
        auto = placed and key in state.matched
        box = state.overrides.get(clip.video, state.boxes[key]) if placed else None
        own = state.frames.get(clip.video)
        prediction = files.folder / f"{stem}{PREDICTION_SUFFIX}"
        has_times = None if clip.timestamps is None else clip.timestamps.is_file()
        duration = self.span(clip.timestamps, TIME_COLUMN) if has_times else None
        if duration is None:
            duration = self.span(prediction, "time")
        return {
            "key": key_of(key),
            "stem": stem,
            "video": posix(clip.video),
            "placed": placed,
            "by": None if not placed else "auto" if auto else "user",
            "score": state.matched[key] if auto else None,
            "box": None if box is None else [int(v) for v in box],
            "predicted": (files.folder / f"{stem}{PREDICTION_SUFFIX}").is_file(),
            "has_qc": (files.folder / f"{stem}{QC_SUFFIX}").is_file(),
            "timestamps": has_times,
            "frame_rate": clip.frame_rate,
            "duration": duration,
            "frame": None if own is None else [int(v) for v in own],
            "input_scale": round(
                state.frame_of(clip.video)[0] / state.target_size[0], 3
            ),
        }

    def measure_set(self, files: SetFiles, opened: Opened) -> dict:
        """The contract's ``MeasureSet``."""
        state = opened.state
        return {
            "name": files.name,
            "checkpoint": posix(opened.checkpoint),
            "frame": list(state.target_size),
            "box_size": state.box_size,
            "videos": [self.row(files, opened, r) for r in state.recordings],
        }

    # ---- review ----------------------------------------------------------------------

    def _remember(self, cache: OrderedDict, key, value):
        with self._guard:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > CACHED:
                cache.popitem(last=False)
        return value

    def table(self, path: Path) -> dict | None:
        """A prediction's columns as arrays (cached while the file is unchanged), or
        None without one."""
        stamp = _stamp(path)
        if stamp is None:
            return None
        cached = self._tables.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        frame = pd.read_parquet(path)
        time = frame["time"].to_numpy(float)
        signal = frame["signal"].to_numpy(float)
        inhale = (
            time[frame["inhale"].to_numpy(bool)] if "inhale" in frame else np.empty(0)
        )
        peaks, troughs = _dsp(time, signal)
        columns = {
            "time": time,
            "signal": signal,
            "onset": frame["onset"].to_numpy(float) if "onset" in frame else None,
            "inhale": inhale,
            "frame": frame["frame"].to_numpy(np.int64) if "frame" in frame else None,
            "peaks": peaks,
            "troughs": troughs,
        }
        return self._remember(self._tables, path, (stamp, columns))[1]

    def video(self, files: SetFiles, stem: str) -> Path:
        """The original video of the set's list named *stem* (never a path from the
        client): ``404`` when the list has none."""
        videos = self.videos(files)
        if checked_stem(stem) not in videos:
            raise ApiError(404, f"no video {stem} in predictions/{files.name}")
        return videos[stem]

    def videos(self, files: SetFiles) -> dict[str, Path]:
        """The videos of the set's list by stem (cached while the list is unchanged)."""
        key = (files.list, _stamp(files.list))
        videos = self._videos.get(key)
        if videos is None:
            try:
                clips = self.project.load_list(files.list).resolve()
            except (OSError, ValueError) as exc:
                raise ApiError(400, f"cannot read predictions/{files.name}: {exc}")
            videos = {c.video.stem: c.video for c in clips if c.video is not None}
            self._remember(self._videos, key, videos)
        return videos

    def predicted(self, files: SetFiles, suffix: str = PREDICTION_SUFFIX) -> list[Path]:
        """The files of the set's folder ending *suffix* that belong to a video of
        its current list (a video taken out keeps its files, which no longer count)."""
        stems = self.videos(files)
        return sorted(
            path
            for path in files.folder.glob(f"*{suffix}")
            if path.name[: -len(suffix)] in stems
        )

    def probe(self, video: Path) -> tuple[int, float]:
        """The container's frame count and duration (ffprobe; cached while the file
        is unchanged)."""
        from ..video import count_frames, probe_duration

        key = (video, _stamp(video))
        found = self._probes.get(key)
        if found is None:
            try:
                found = count_frames(video), probe_duration(video)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                raise ApiError(
                    400, f"cannot read the frames of {video.name}: {exc}", "unreadable"
                ) from None
            self._remember(self._probes, key, found)
        return found

    def fragments(self, video: Path) -> dict | None:
        """Where the video's fragments are (:func:`.mp4.fragments`; cached while the
        file is unchanged)."""
        key = (video, _stamp(video))
        if key in self._fragments:
            return self._fragments[key]
        try:
            found = fragments(video)
        except OSError as exc:
            raise ApiError(400, f"cannot read {video.name}: {exc}") from None
        return self._remember(self._fragments, key, found)

    def quality(self, files: SetFiles, good_f1: float):
        """The set's :class:`~zephyr.app.quality.QualityState` (every report read
        once, then kept while no report or the predictions' record changes: the list
        asks for every video's windows)."""
        from .quality import QualityState

        reports = sorted(files.folder.glob(f"*{QC_SUFFIX}"))
        stamp = (
            tuple((p.name, _stamp(p)) for p in reports),
            _stamp(files.folder / SETTINGS),
        )
        key = (files.folder, good_f1)
        cached = self._quality.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        found = QualityState(files.folder, good_f1)
        return self._remember(self._quality, key, (stamp, found))[1]

    def origin(self, files: SetFiles, stem: str) -> float | None:
        """Where the video's trace starts (its clock), or None before a prediction."""
        table = self.table(files.prediction(stem))
        if table is None or not len(table["time"]):
            return None
        return float(table["time"][0])

    def entry(self, files: SetFiles, stem: str):
        """The video's cache entry and its frame times, or None when not cached."""
        checked_stem(stem)
        key = (files.list, _stamp(files.list), stem)
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        clip_list = self.project.load_list(files.list)
        found = None
        for clip in clip_list.resolve():
            if clip.video is not None and clip.video.stem == stem and clip.box:
                entry = features.lookup(
                    clip, clip_list.preprocess, self.project.cache_dir
                )
                if entry is not None:
                    reader = features.reader(entry)
                    found = (reader, reader.frame_times())
                break
        if found is None:
            return None
        return self._remember(self._entries, key, found)


def _checked_rate(rate: float | None) -> float | None:
    if rate is not None and rate <= 0:
        raise ApiError(400, f"{rate:g} is not a frame rate (frames per second)")
    return rate


QC_REFERENCE = "qc-reference.json"
"""The quality-control reference ``predict`` finds beside a checkpoint
(``quality_control.report.REFERENCE``)."""


def _calibrated_for(checkpoint: Path, threshold: float) -> None:
    """Refuse at once what ``predict --quality-control`` refuses after loading the
    network: an onset threshold other than the one the reference beside *checkpoint*
    was calibrated at (``quality_control.report.load_reference``)."""
    path = checkpoint.parent / QC_REFERENCE
    try:
        calibrated_at = json.loads(path.read_text(encoding="utf-8")).get(
            "head_threshold"
        )
    except (OSError, ValueError, AttributeError):
        return  # no reference, or one predict reports on itself
    if calibrated_at is not None and calibrated_at != threshold:
        raise ApiError(
            400,
            f"quality control compares against {path.as_posix()}, calibrated at "
            f"onset threshold {calibrated_at:g}: predict at {calibrated_at:g}, or "
            f"build the reference again at {threshold:g} (zephyr quality-control)",
            "threshold_not_calibrated",
            calibrated_at=calibrated_at,
        )


def _network(checkpoint: Path) -> tuple[dict, int]:
    """*checkpoint*'s ``[preprocess]`` and square crop, read as ``clips scan
    --checkpoint`` reads them; a ``400 bad_checkpoint`` when it is not a network to
    predict with."""
    if not checkpoint.is_file():
        raise ApiError(400, f"no checkpoint {checkpoint.as_posix()}", "bad_checkpoint")
    try:
        recipe, crop = checkpoint_recipe(checkpoint)
    except SystemExit as exc:
        raise ApiError(400, str(exc), "bad_checkpoint") from None
    except Exception as exc:  # noqa: BLE001  torch.load of a file that is not one
        raise ApiError(
            400, f"{checkpoint.as_posix()} is not a checkpoint: {exc}", "bad_checkpoint"
        ) from None
    if crop is None or crop[0] != crop[1]:
        raise ApiError(
            400,
            f"{checkpoint.as_posix()} does not say one square crop size",
            "bad_checkpoint",
        )
    return recipe, crop[0]


def copy_plan(clip_list: ClipList, recipe: dict, crop: int) -> dict:
    """What a copy of *clip_list* for a network on *recipe* frames and *crop* boxes
    keeps: the boxes (and frames of their own) only when both sizes are the same."""
    old_frame = list(clip_list.preprocess.target_size)
    new_frame = [int(v) for v in recipe["target_size"]]
    boxes = [c.box for c in clip_list.clip if c.box is not None]
    sizes = {(w, h) for _, _, w, h in boxes}
    old_crop = next(iter(sizes))[0] if len(sizes) == 1 else None
    carry = bool(boxes) and old_frame == new_frame and sizes == {(crop, crop)}
    if carry:
        why = None
    elif not boxes:
        why = "no crop is placed yet"
    elif old_frame != new_frame:
        why = (
            f"its frames are {new_frame[0]}x{new_frame[1]}, "
            f"not {old_frame[0]}x{old_frame[1]}"
        )
    else:
        why = f"its crop is {crop} px, not {old_crop or 'the same'}"
    return {
        "videos": len(clip_list.clip),
        "placed": len(boxes),
        "carry": carry,
        "why": why,
        "frame": [old_frame, new_frame],
        "crop": [old_crop, crop],
    }


def retarget(text: str, checkpoint: Path, recipe: dict, crop: int, carry: bool) -> str:
    """The clip list *text* for *checkpoint*: its ``[preprocess]``, the note ``clips
    scan --checkpoint`` writes, and every clip's box and own frame taken off unless
    *carry*. Every other field (frame rates, timestamps, comments) is kept."""
    note = f"# For predicting with {checkpoint}: every box must be {crop}x{crop}."
    lines = text.splitlines(keepends=True)
    at = next((i for i, ln in enumerate(lines[:5]) if NOTE.match(ln.strip())), None)
    if at is None:
        lines.insert(0, note + "\n")
    else:
        lines[at] = note + "\n"
    doc = tomlkit.parse("".join(lines))
    table = tomlkit.table()
    for key, value in recipe.items():
        table.add(key, list(value) if isinstance(value, list | tuple) else value)
    doc["preprocess"] = table
    if not carry:
        for entry in doc.get("clip", []):
            for key in ("box", "frame"):
                if key in entry:
                    del entry[key]
    return tomlkit.dumps(doc)


def _no_timestamps(lacking: list[str], template: str = DEFAULT_TIMESTAMPS) -> ApiError:
    """The refusal of videos without a timestamps file when no frame rate is given:
    a rate is never guessed."""
    named = template.replace("{stem}", "<name>")
    return ApiError(
        400,
        f"{len(lacking)} video(s) have no timestamps file ({named} "
        f"beside each); give their frames per second: {', '.join(lacking)}",
        "no_timestamps",
        videos=lacking,
    )


def _outdated(files: SetFiles, before, after, clips) -> list[str]:
    """The stems, predicted already, whose clip the new list *after* (resolved:
    *clips*) predicts otherwise than *before* did: another crop, frame, timestamps,
    frame rate or ``[preprocess]``. Their predictions stay until predicted again."""
    if before is None:
        return []

    def made(clip_list, resolved):
        return {
            canonical(c.video): (
                c.box,
                c.frame,
                c.timestamps and canonical(c.timestamps),
                c.frame_rate,
                clip_list.preprocess,
            )
            for c in resolved
            if c.video is not None
        }

    try:
        old = made(before, before.resolve())
    except ValueError:
        return []
    new = made(after, clips)
    stems = {canonical(c.video): c.video.stem for c in clips if c.video is not None}
    return sorted(
        stems[key]
        for key, how in new.items()
        if key in old
        and old[key] != how
        and (files.folder / f"{stems[key]}{PREDICTION_SUFFIX}").is_file()
    )


def _sha256(path: Path) -> str:
    """A checkpoint's SHA-256 as ``predict`` records it (``checkpoint_hash``, whose
    module imports torch)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _refuse_other_predictions(files: SetFiles, checkpoint: Path) -> None:
    """A ``409 other_checkpoint`` when the set's folder holds predictions of another
    network than *checkpoint* (by its bytes, as ``predict`` refuses them): a set made
    there would count them as its own and could never be predicted. They are never
    deleted; the set is made under a new name."""
    try:
        record = json.loads((files.folder / SETTINGS).read_text())
        sha, recorded = record["checkpoint_sha256"], record.get("checkpoint")
    except (OSError, ValueError, KeyError, TypeError):
        return  # no predictions yet
    if sha != _sha256(checkpoint):
        raise ApiError(
            409,
            f"predictions/{files.name} holds predictions of another checkpoint "
            f"({recorded}); give the set a new name (they are kept)",
            "other_checkpoint",
            checkpoint=recorded,
        )


def _free_bytes(folder: Path) -> int:
    """Free space on the drive that holds *folder* (or would)."""
    drive = folder
    while not drive.exists() and drive.parent != drive:
        drive = drive.parent
    return shutil.disk_usage(drive).free


def measure_router(state: AppState) -> APIRouter:
    """Every ``/measure`` route of the contract."""
    router = APIRouter(prefix="/measure")
    sets = Sets(state)

    @router.post("/preview")
    def preview(body: PreviewBody) -> dict:
        folder = checked_path(body.folder, "folder")
        glob = checked_glob(body.glob)
        rule = scan_rule(body.timestamps)
        if not folder.is_dir():
            raise ApiError(404, f"{folder.as_posix()} is not a folder")
        found = preview_scan(folder, glob, rule)
        return {
            "videos": [
                {
                    "path": posix(f.video),
                    "name": f.video.name,
                    "has_timestamps": f.timestamps,
                }
                for f in found
            ]
        }

    @router.post("/sets")
    def create(body: NewSet) -> dict:
        name = set_name(body.name)
        project = sets.project
        folder = checked_path(body.folder, "folder")
        glob = checked_glob(body.glob)
        rule = scan_rule(body.timestamps)
        checkpoint = checked_path(body.checkpoint, "checkpoint")
        if not folder.is_dir():
            raise ApiError(404, f"{folder.as_posix()} is not a folder")
        if not checkpoint.is_file():
            raise ApiError(400, f"no checkpoint {checkpoint.as_posix()}")
        rate = _checked_rate(body.frame_rate)
        found = preview_scan(folder, glob, rule)
        if not found:
            raise ApiError(400, f"no videos match {glob} in {folder.as_posix()}")
        lacking = [f.video.name for f in found if not f.timestamps]
        if lacking and rate is None:
            raise _no_timestamps(lacking, rule.timestamps)
        files = SetFiles(name, project.predictions_dir / name)
        with sets.lock(files):
            _refuse_other_predictions(files, checkpoint)  # before asking to replace
            replaced = files.list.exists()
            if replaced and not body.replace:
                raise ApiError(
                    409,
                    f"predictions/{name} has a list of videos already",
                    "set_exists",
                )
            argv = ["scan", str(folder), "--glob", glob, "-o", str(files.list)]
            argv += ["--checkpoint", str(checkpoint)]
            if rate is not None:  # every video on it: the timestamps are not read
                argv += ["--frame-rate", repr(float(rate))]
            elif rule.timestamps != DEFAULT_TIMESTAMPS:
                argv += ["--timestamps", rule.timestamps]
            prepare = [str(files.list), "--prepare"]
            prepare += ["--frame-dir", str(project.frames_dir)]
            jobs = [
                Job("clips", argv, project.root),
                Job("annotate", prepare, project.root),
            ]
            sets.write_meta(files, {"checkpoint": posix(checkpoint), "crops": {}})
            sets.forget(files)
            state.log.add(
                "app",
                f"{'Replaced' if replaced else 'Made'} the set {name}: "
                f"{len(found)} video(s), {len(found) - len(lacking)} with timestamps"
                + (
                    f" ({rule.timestamps})"
                    if rule.timestamps != DEFAULT_TIMESTAMPS
                    else ""
                ),
            )
            record = state.jobs.submit(jobs, f"Reading the videos of {name}")
        return {"job": record.to_json()}

    @router.get("/sets/{name}")
    def get_set(name: str) -> dict:
        files = sets.files(name)
        with sets.lock(files):
            return sets.measure_set(files, sets.opened(files))

    @router.post("/sets/{name}/videos")
    def add_videos(name: str, body: NewVideos) -> dict:
        """Add videos to the list, then cache a frame of
        each for its crop (``annotate --prepare``)."""
        files = sets.files(name)
        project = sets.project
        rate = _checked_rate(body.frame_rate)
        if not body.paths:
            raise ApiError(400, "no videos to add")
        paths = [checked_path(p, "video") for p in body.paths]
        missing = [p.as_posix() for p in paths if not p.is_file()]
        if missing:
            raise ApiError(404, f"no video file {', '.join(missing)}")
        with sets.lock(files):
            clip_list = project.load_list(files.list)
            listed = {
                canonical(c.video.resolve())
                for c in clip_list.resolve(include_excluded=True)
                if c.video is not None
            }
            new = list(
                dict.fromkeys(
                    p.resolve() for p in paths if canonical(p.resolve()) not in listed
                )
            )
            if not new:
                raise ApiError(
                    400, f"every video given is in predictions/{name} already"
                )
            derive = clip_list.derive
            lacking = []
            for video in new:
                fields = derive.fields(video)
                stamps = fields and video.parent / derive.timestamps.format(**fields)
                if not (stamps and stamps.is_file()):
                    lacking.append(video)
            if lacking and rate is None:
                raise _no_timestamps([v.name for v in lacking])
            try:  # the rate is only for the videos without timestamps
                update_clip_list(
                    files.list,
                    add=new,
                    unlabelled=True,
                    rates={v: rate for v in lacking},
                )
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            sets.forget(files)
            state.log.add(
                "app",
                f"Added {len(new)} video(s) to {name}: "
                + ", ".join(v.name for v in new),
            )
            prepare = [str(files.list), "--prepare"]
            prepare += ["--frame-dir", str(project.frames_dir)]
            record = state.jobs.submit(
                [Job("annotate", prepare, project.root)],
                f"Reading the videos added to {name}",
            )
        return {"job": record.to_json()}

    @router.get("/sets/{name}/recording")
    def recording_of_video(name: str, path: str) -> dict:
        """What Add data prefills on picking *path*: its stated frame rate and its
        timestamps file found by the set's naming or the defaults (no sensor)."""
        video = checked_path(path, "video")
        files = sets.files(name)
        try:
            derive = sets.project.load_list(files.list).derive
        except (ValueError, OSError):  # a list that does not load: the defaults
            derive = Derive()
        return recording_files(video, derive, sensor=False)

    @router.post("/sets/{name}/clip")
    def add_clip(name: str, body: OneClip) -> dict:
        """Add data: one video by its files, whatever its name (its session is its
        stem, it has no sensor), then cache a frame of it for its crop."""
        from ..clips import add_clip as write_clip

        files = sets.files(name)
        project = sets.project
        with sets.lock(files):
            clip_list = project.load_list(files.list)
            video, stamps, rate = checked_one_clip(
                body, clip_list, f"predictions/{name}"
            )
            try:
                write_clip(
                    files.list,
                    video,
                    group=video.stem,
                    thermistor=None,
                    timestamps=stamps,
                    frame_rate=rate,
                )
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            sets.forget(files)
            state.log.add(
                "app",
                f"Added {video.name} to {name} by its files"
                + (f" on {rate:g} frames per second" if rate is not None else ""),
            )
            prepare = [str(files.list), "--prepare"]
            prepare += ["--frame-dir", str(project.frames_dir)]
            record = state.jobs.submit(
                [Job("annotate", prepare, project.root)],
                f"Reading the videos added to {name}",
            )
        return {"job": record.to_json()}

    def take_out(name: str, keys: list[str]) -> dict:
        """Take recordings' videos out of the list in one write (the video files
        are never touched); their prediction files stay in the folder but no
        longer count as the set's."""
        files = sets.files(name)
        wanted = {recording_of(k): k for k in keys}
        with sets.lock(files):
            clips = sets.project.load_list(files.list).resolve(include_excluded=True)
            found = [
                r
                for r in recordings_of([c for c in clips if c.video])
                if r.key in wanted
            ]
            missing = set(wanted) - {r.key for r in found}
            if missing:
                shown = ", ".join(sorted(wanted[k] for k in missing))
                raise ApiError(404, f"no video {shown} in predictions/{name}")
            gone = {clip.video for r in found for clip in r.clips}
            try:
                update_clip_list(files.list, remove=gone)
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            sets.forget(files)
            meta = sets.meta(files)
            marks = meta.get("crops") or {}
            if set(marks) & set(wanted):
                meta["crops"] = {k: v for k, v in marks.items() if k not in wanted}
                sets.write_meta(files, meta)
            names = sorted(v.name for v in gone)
            state.log.add(
                "app",
                f"Took {', '.join(names[:10])}"
                + (f" and {len(names) - 10} more" if len(names) > 10 else "")
                + f" out of {name} (the files are kept)",
            )
            return sets.measure_set(files, sets.opened(files))

    @router.delete("/sets/{name}/videos/{key}")
    def remove_video(name: str, key: str) -> dict:
        """Take a recording's videos out of the list; their prediction files stay."""
        return take_out(name, [key])

    @router.post("/sets/{name}/videos/remove")
    def remove_videos(name: str, body: Keys) -> dict:
        """``remove_video`` for many at once: one request, one write."""
        return take_out(name, list(dict.fromkeys(body.keys)))

    @router.post("/sets/{name}/videos/settings")
    def video_settings(name: str, body: VideoSettings) -> dict:
        """Set what videos have of their own: input scale (in
        process) and frame rate (in the list). The crop and the list's
        frame are the network's and are not settable here."""
        files = sets.files(name)
        given = body.model_fields_set
        if not given & {"input_scale", "frame_rate"}:
            raise ApiError(400, "give input_scale or frame_rate")
        if "input_scale" in given and body.input_scale is None:
            raise ApiError(400, "input_scale: give a number (1: the list's frame)")
        with sets.lock(files):
            opened = sets.opened(files)
            chosen = [sets.recording(opened, k) for k in dict.fromkeys(body.keys)]
            said = []
            if "frame_rate" in given:
                videos = {c.video for r in chosen for c in r.clips}
                try:
                    update_clip_list(
                        files.list, rates={v: body.frame_rate for v in videos}
                    )
                except ValueError as exc:
                    raise ApiError(400, f"the list is unchanged: {exc}") from None
                sets.forget(files)
                opened = sets.opened(files)
                chosen = [sets.recording(opened, key_of(r.key)) for r in chosen]
                said.append(
                    f"frame rate {body.frame_rate:g}"
                    if body.frame_rate is not None
                    else "frame rate taken off (timestamps again)"
                )
            if body.input_scale is not None:
                boxes = opened.state
                for recording in chosen:
                    was = boxes.is_placed(recording.key)
                    boxes.select(recording.key)
                    boxes.set_input_scale(body.input_scale)
                    if not was:  # a frame of its own keeps a box; it is not placed
                        boxes.placed.discard(recording.key)
                sets.save(files, opened)
                said.append(f"input scale {body.input_scale:g}")
            state.log.add(
                "app",
                f"Set {' and '.join(said)} for {len(chosen)} video(s) of {name}",
            )
            return sets.measure_set(files, opened)

    @router.get("/sets/{name}/list")
    def read_list(name: str) -> dict:
        """The set's clip list as text, and the version a save must name."""
        files = sets.files(name)
        with sets.lock(files):
            data = files.list.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ApiError(
                400, f"predictions/{name}/{VIDEO_LIST} is not UTF-8"
            ) from None
        return {"text": text, "version": list_version(data)}

    @router.put("/sets/{name}/list")
    def save_list(name: str, body: ListText) -> dict:
        """Save the set's clip list from text: loaded as every route loads it (an
        invalid one is refused with the loader's message and nothing replaced), not
        over a file changed since it was read unless *overwrite*, written atomically.
        Its predictions are kept; ``outdated`` names those whose clip changed."""
        files = sets.files(name)
        project = sets.project
        shown = f"predictions/{name}/{VIDEO_LIST}"
        data = body.text.encode("utf-8")
        with sets.lock(files):
            part = files.list.with_name(VIDEO_LIST + ".part")
            part.write_bytes(data)
            try:
                try:
                    clip_list = project.load_list(part)
                    clips = clip_list.resolve()
                except (ValueError, OSError) as exc:  # a TOML error is a ValueError
                    why = str(exc).replace(str(part.resolve()), shown)
                    raise ApiError(
                        400, f"{shown} is not saved: {why}", "invalid_list"
                    ) from None
                current = files.list.read_bytes()
                if list_version(current) != body.version and not body.overwrite:
                    raise ApiError(
                        409,
                        f"{shown} changed on disk since it was read",
                        "list_changed",
                        version=list_version(current),
                    )
                try:
                    before = project.load_list(files.list)
                except (ValueError, OSError):
                    before = None
                part.replace(files.list)
            finally:
                part.unlink(missing_ok=True)
            sets.forget(files)
            outdated = _outdated(files, before, clip_list, clips)
            state.log.add(
                "app",
                f"Saved {shown} from the editor: {len(clips)} video(s)"
                + (" (over a change on disk)" if body.overwrite else "")
                + (
                    f"; changed since predicted: {', '.join(outdated)}"
                    if outdated
                    else ""
                ),
            )
            unready = [
                c.video
                for c in clips
                if c.video is not None
                and not frame_path(project.frames_dir, c.video).exists()
            ]
            record = None
            if unready:  # as adding videos does: a frame of each for its crop
                prepare = [str(files.list), "--prepare"]
                prepare += ["--frame-dir", str(project.frames_dir)]
                record = state.jobs.submit(
                    [Job("annotate", prepare, project.root)],
                    f"Reading the videos added to {name}",
                )
        return {
            "text": body.text,
            "version": list_version(data),
            "outdated": outdated,
            "job": None if record is None else record.to_json(),
        }

    @router.post("/sets/{name}/check")
    def check_files(name: str) -> dict:
        """Read every file of the set's saved list and report what would be refused
        (``zephyr clips check``), as a job."""
        files = sets.files(name)
        project = sets.project
        record = state.jobs.submit(
            [Job("clips", ["check", str(files.list)], project.root)],
            f"Checking the files of {name}",
        )
        return {"job": record.to_json()}

    @router.post("/sets/{name}/copy/plan")
    def plan_copy(name: str, body: CopyPlan) -> dict:
        """What a copy of the set for another network would hold (nothing written)."""
        files = sets.files(name)
        recipe, crop = _network(checked_path(body.checkpoint, "checkpoint"))
        with sets.lock(files):
            return copy_plan(sets.project.load_list(files.list), recipe, crop)

    @router.post("/sets/{name}/copy")
    def copy_set(name: str, body: CopySet) -> dict:
        """A new set of the same videos for another network: its list (written here,
        as Add videos writes one) with that network's ``[preprocess]``, the boxes
        only when the crop and frame sizes are the same. The set copied is only
        read; nothing is predicted."""
        files = sets.files(name)
        project = sets.project
        new = SetFiles(set_name(body.name), project.predictions_dir / body.name)
        if new.folder.exists():
            raise ApiError(
                409,
                f"predictions/{new.name} exists already: choose another name",
                "set_exists",
            )
        checkpoint = checked_path(body.checkpoint, "checkpoint")
        recipe, crop = _network(checkpoint)
        with sets.lock(files):
            clip_list = project.load_list(files.list)
            text = files.list.read_text(encoding="utf-8")
            meta = sets.meta(files)
            marks = meta.get("crops") or {}
            own = meta.get("own_frames") or {}
        plan = copy_plan(clip_list, recipe, crop)
        built = retarget(text, checkpoint, recipe, crop, plan["carry"])
        try:
            made = ClipList.model_validate(
                tomllib.loads(built),
                context={"base": new.folder, "check_files": False},
            )
        except (ValidationError, ValueError) as exc:
            raise ApiError(400, f"the copy of {name} does not load: {exc}") from None
        with sets.lock(new):
            if new.folder.exists():
                raise ApiError(
                    409, f"predictions/{new.name} exists already", "set_exists"
                )
            new.folder.mkdir(parents=True)
            try:
                part = new.list.with_name(VIDEO_LIST + ".part")
                part.write_text(built, encoding="utf-8")
                part.replace(new.list)
                sets.write_meta(
                    new,
                    {
                        "checkpoint": posix(checkpoint),
                        "crops": marks if plan["carry"] else {},
                        "own_frames": own if plan["carry"] else {},
                        "copied_from": name,
                    },
                )
            except BaseException:
                shutil.rmtree(new.folder, ignore_errors=True)
                raise
        state.log.add(
            "app",
            f"Made the set {new.name} from {name} for {checkpoint.as_posix()}: "
            f"{plan['videos']} video(s), "
            + (
                f"{plan['placed']} crop(s) kept"
                if plan["carry"]
                else f"no crop kept ({plan['why']})"
            ),
        )
        lacking = [
            c
            for c in made.resolve(include_excluded=True)
            if c.video is not None
            and not frame_path(project.frames_dir, c.video).is_file()
        ]
        job = None
        if lacking:
            prepare = [
                str(new.list),
                "--prepare",
                "--frame-dir",
                str(project.frames_dir),
            ]
            job = state.jobs.submit(
                [Job("annotate", prepare, project.root)],
                f"Reading the videos of {new.name}",
            ).to_json()
        return {"name": new.name, "carried": plan["carry"], "job": job, **plan}

    @router.get("/sets/{name}/frames/{key}.png")
    def frame(name: str, key: str) -> Response:
        files = sets.files(name)
        with sets.lock(files):
            opened = sets.opened(files)
            recording = sets.recording(opened, key)
            frames = sets.frames(opened, recording)
            target = opened.state.frame_of(recording.clips[0].video)
        if not frames:
            raise ApiError(404, f"no cached frame of {recording.clips[0].video.name}")
        return _png(downsample(frames[0], target))

    @router.put("/sets/{name}/boxes/{key}")
    def place(name: str, key: str, body: Centre) -> dict:
        files = sets.files(name)
        with sets.lock(files):
            opened = sets.opened(files)
            recording = sets.recording(opened, key)
            opened.state.select(recording.key)
            opened.state.place(body.cx, body.cy)
            sets.save(files, opened)
            row = sets.row(files, opened, recording)
            state.log.add(
                "app",
                f"Placed the crop of {recording.clips[0].video.name} in {name} at "
                f"{row['box']}",
            )
            return row

    @router.delete("/sets/{name}/boxes/{key}")
    def remove(name: str, key: str) -> dict:
        files = sets.files(name)
        with sets.lock(files):
            opened = sets.opened(files)
            recording = sets.recording(opened, key)
            opened.state.select(recording.key)
            opened.state.reset()
            sets.save(files, opened)
            state.log.add(
                "app",
                f"Removed the crop of {recording.clips[0].video.name} in {name}",
            )
            return sets.row(files, opened, recording)

    @router.post("/sets/{name}/boxes/auto")
    def auto(name: str) -> dict:
        files = sets.files(name)
        with sets.lock(files):
            opened = sets.opened(files)
            before = set(opened.state.matched)
            try:
                opened.state.auto(lambda r: sets.frames(opened, r))
            except ValueError as exc:
                raise ApiError(400, str(exc)) from None
            sets.save(files, opened)
            scores = [s for k, s in opened.state.matched.items() if k not in before]
            state.log.add(
                "app",
                f"Auto placed {len(scores)} crop(s) in {name}"
                + (f"; lowest match {min(scores):.2f}" if scores else ""),
            )
            return sets.measure_set(files, opened)

    @router.post("/sets/{name}/predict")
    def predict(name: str, body: PredictBody) -> dict:
        files = sets.files(name)
        project = sets.project
        with sets.lock(files):
            opened = sets.opened(files)
            boxes = opened.state
            unplaced = [
                r.clips[0].video.name
                for r in boxes.recordings
                if not boxes.is_placed(r.key) and r.key not in boxes.excluded
            ]
            if unplaced:
                raise ApiError(
                    400,
                    f"{len(unplaced)} video(s) have no crop yet: {', '.join(unplaced)}",
                    "unplaced",
                    videos=unplaced,
                )
            if body.quality and body.head_threshold is not None:
                _calibrated_for(opened.checkpoint, float(body.head_threshold))
            done = sets.predicted(files)
            if done and body.restart is None:
                raise ApiError(
                    409,
                    f"predictions/{name} has {len(done)} prediction(s) already",
                    "predictions_exist",
                    count=len(done),
                )
            if body.keep_frames and not body.confirm_cache:
                try:
                    need = cache_need([files.list], project.cache_dir)
                except ValueError:
                    need = None  # the command says what is wrong with the list
                if need is not None and need.todo:
                    raise ApiError(
                        409,
                        f"keeping the frames writes about {need.bytes} bytes into "
                        f"cache/ for {need.todo} video(s)",
                        "cache_space",
                        need_bytes=need.bytes,
                        free_bytes=_free_bytes(project.cache_dir),
                        todo=need.todo,
                        cached=need.cached,
                        unknown=need.unknown,
                    )
            argv = ["--checkpoint", str(opened.checkpoint), "--clips", str(files.list)]
            argv += ["--out", str(files.folder)]
            if body.restart:
                argv.append("--restart")
            if body.keep_frames:
                argv += ["--cache", str(project.cache_dir)]
            if body.quality:
                argv.append("--quality-control")
            advanced = []  # passed only when set: unset is the command's own default
            if body.head_threshold is not None:
                argv += ["--head-threshold", repr(float(body.head_threshold))]
                advanced.append(f"onset threshold {body.head_threshold:g}")
            if body.device is not None:
                argv += ["--device", body.device]
                advanced.append(f"device {body.device}")
            confirmed = (
                [{True: "predict all again", False: "only the new ones"}[body.restart]]
                if body.restart is not None
                else []
            )
            if body.keep_frames and body.confirm_cache:
                confirmed.append("the cache space")
            state.log.add(
                "app",
                f"Asked to predict breathing in {name} (quality control "
                f"{'on' if body.quality else 'off'}, frames "
                f"{'kept' if body.keep_frames else 'not kept'}"
                + "".join(f", {a}" for a in advanced)
                + ")"
                + (f"; confirmed {' and '.join(confirmed)}" if confirmed else ""),
            )
            record = state.jobs.submit(
                [Job("predict", argv, project.root)], f"Predicting breathing in {name}"
            )
        return {"job": record.to_json()}

    @router.get("/sets/{name}/videos/{stem}/trace")
    def trace(
        name: str,
        stem: str,
        t0: float | None = Query(None, allow_inf_nan=False),
        t1: float | None = Query(None, allow_inf_nan=False),
        px: int = Query(DEFAULT_PX, ge=1, le=MAX_PX),
    ) -> dict:
        files = sets.files(name, listed=False)
        table = sets.table(files.prediction(stem))
        if table is None:
            raise ApiError(404, f"no prediction of {stem} in predictions/{name}")
        time = table["time"]
        origin = float(time[0]) if len(time) else 0.0
        t = time - origin
        duration = float(t[-1]) if len(t) else 0.0
        lo_t = 0.0 if t0 is None else t0
        hi_t = duration if t1 is None else t1
        centres, lo, hi = envelope(t, table["signal"], lo_t, hi_t, px)
        onset = (
            envelope(t, table["onset"], lo_t, hi_t, px)[2]
            if table["onset"] is not None
            else np.empty(0)
        )
        inhales = _within(table["inhale"] - origin, lo_t, hi_t)
        rate_start, rate_end, rate_hz = rate_bins(
            table["inhale"] - origin, lo_t, hi_t, px
        )
        return {
            "origin": origin,
            "duration": duration,
            "t": _finite(centres),
            "lo": _finite(lo),
            "hi": _finite(hi),
            "onset": _finite(onset),
            "inhales": _finite(inhales),
            "threshold": _number(_threshold(files.folder)),
            "peaks": _finite(_within(table["peaks"] - origin, lo_t, hi_t)),
            "troughs": _finite(_within(table["troughs"] - origin, lo_t, hi_t)),
            "rate": {
                "start": _finite(rate_start),
                "end": _finite(rate_end),
                "hz": _finite(rate_hz),
            },
        }

    @router.get("/sets/{name}/videos/{stem}/media")
    def media(name: str, stem: str) -> FileResponse:
        """The original video, ``Range`` answered with ``206`` (Starlette's
        ``FileResponse``) so a ``<video>`` element can seek."""
        files = sets.files(name)
        video = sets.video(files, stem)
        if not video.is_file():
            raise ApiError(404, f"{posix(video)} is gone")
        kind = VIDEO_TYPES.get(video.suffix.lower())
        if kind is None:
            kind = mimetypes.guess_type(video.name)[0] or "application/octet-stream"
        return FileResponse(video, media_type=kind)

    @router.get("/sets/{name}/videos/{stem}/fragments")
    def media_fragments(name: str, stem: str) -> dict | None:
        """The byte ranges of the video's fragments when it is a fragmented MP4 (a
        browser then fetches them itself rather than reading every one before the
        first frame); null for any other video."""
        files = sets.files(name)
        video = sets.video(files, stem)
        if not video.is_file():
            raise ApiError(404, f"{posix(video)} is gone")
        return sets.fragments(video)

    @router.get("/sets/{name}/videos/{stem}/clock")
    def clock(name: str, stem: str) -> dict:
        """Trace time to the video's frames, from the prediction's ``frame`` column,
        and the container's frame count and duration: no frame rate anywhere."""
        files = sets.files(name)
        video = sets.video(files, stem)
        table = sets.table(files.prediction(stem))
        if table is None or not len(table["time"]):
            raise ApiError(404, f"no prediction of {stem} in predictions/{name}")
        if table["frame"] is None:
            raise ApiError(
                404, f"the prediction of {stem} does not say its frames: predict again"
            )
        frames, duration = sets.probe(video)
        rows = np.unique(
            np.linspace(0, len(table["time"]) - 1, CLOCK_POINTS).round().astype(int)
        )
        return {
            "duration": float(duration),
            "frames": int(frames),
            "t": _finite(table["time"][rows] - table["time"][0]),
            "frame": table["frame"][rows].tolist(),
        }

    @router.get("/sets/{name}/videos/{stem}/crop")
    def crop(
        name: str, stem: str, t: float = Query(0.0, allow_inf_nan=False)
    ) -> Response:
        files = sets.files(name)
        found = sets.entry(files, stem)
        if found is None:
            raise ApiError(404, f"{stem}'s frames are not in the cache")
        reader, times = found
        if not len(times):
            raise ApiError(404, f"{stem}'s frames are not in the cache")
        origin = sets.origin(files, stem)
        wanted = (times[0] if origin is None else origin) + t
        k = int(np.clip(np.searchsorted(times, wanted), 0, len(times) - 1))
        if k > 0 and abs(times[k - 1] - wanted) <= abs(times[k] - wanted):
            k -= 1
        return _png(reader.read(slice(k, k + 1))[0, 0])

    def listed(files: SetFiles) -> set[str] | None:
        """The stems of the set's current list (None without one): a video taken out
        keeps its report in the folder, which is not the set's any more."""
        return set(sets.videos(files)) if files.list.is_file() else None

    def quality_state(files: SetFiles, good_f1: float | None):
        found = sets.quality(files, GOOD_F1 if good_f1 is None else good_f1)
        if found.empty:
            raise ApiError(
                404, f"no quality-control reports in predictions/{files.name}"
            )
        return found

    @router.get("/sets/{name}/quality")
    def quality(name: str, good_f1: float | None = Query(None, ge=0, le=1)) -> dict:
        from ..quality_control.metrics import MEASURES

        files = sets.files(name, listed=False)
        found = quality_state(files, good_f1)
        measures = found.measures()
        current = listed(files)
        rows = {}
        for measure in measures:
            rows[measure] = []
            for row in found.rows(measure):
                if (
                    row.kind == "video"
                    and current is not None
                    and row.stem not in current
                ):
                    continue
                spread = row.spread()
                rows[measure].append(
                    {
                        "label": row.label,
                        "kind": row.kind,
                        "stem": row.stem,
                        "spread": None
                        if spread is None
                        else [float(v) for v in spread],
                        "n": int(np.isfinite(row.values).sum()),
                    }
                )
        calibration = None
        fitted = found.reference.onset_calibration if found.reference else None
        if fitted:
            calibration = {
                "precision": _number(fitted.get("precision")),
                "ece_raw": _number(fitted.get("ece_raw")),
                "ece": _number(fitted.get("ece")),
                "events": int(fitted.get("events") or 0),
                "reliability": [
                    {
                        "predicted": _number(r.get("predicted")),
                        "observed": _number(r.get("observed")),
                        "n": int(r.get("n") or 0),
                    }
                    for r in fitted.get("reliability") or []
                ],
            }
        return {
            "has_reference": found.reference is not None,
            "split": found.split,
            "good_f1": found.good_f1,
            "measures": [
                {"name": m, "label": MEASURES[m][1], "better": MEASURES[m][2]}
                for m in measures
            ],
            "rows": rows,
            "calibration": calibration,
        }

    @router.get("/sets/{name}/videos/{stem}/windows")
    def windows(
        name: str,
        stem: str,
        measure: str | None = None,
        good_f1: float | None = Query(None, ge=0, le=1),
    ) -> dict:
        from ..quality_control.metrics import MEASURES

        files = sets.files(name, listed=False)
        checked_stem(stem)
        found = quality_state(files, good_f1)
        measures = found.measures()
        measure = measures[0] if measure is None and measures else measure
        if measure not in measures:
            raise ApiError(
                400, f"no measure {measure!r}; the reports hold {', '.join(measures)}"
            )
        over = found.over_time(stem, measure)
        if over.empty:
            raise ApiError(404, f"no quality-control windows of {stem}")
        good = found.good_range(measure)
        good = None if good is None else (float(good[0]), float(good[1]))
        better = MEASURES[measure][2] if measure in MEASURES else None
        origin = sets.origin(files, stem) or 0.0
        out = []
        for row in over.to_dict("records"):
            value = _number(row["value"])
            out.append(
                {
                    "start": float(row["start"]) - origin,
                    "end": float(row["end"]) - origin,
                    "value": value,
                    "percentile": _number(row.get("percentile")),
                    "outside": beyond(value, good, better),
                }
            )
        return {"good_range": None if good is None else list(good), "windows": out}

    @router.get("/sets/{name}/outside")
    def outside(
        name: str,
        measure: str | None = None,
        good_f1: float | None = Query(None, ge=0, le=1),
    ) -> dict:
        """Per video of the set, how many of its windows lie beyond the good range
        (as ``windows``' ``outside``): one request for the whole list."""
        from ..quality_control.metrics import MEASURES

        files = sets.files(name, listed=False)
        found = quality_state(files, good_f1)
        measures = found.measures()
        measure = measures[0] if measure is None and measures else measure
        if measure not in measures:
            raise ApiError(
                400, f"no measure {measure!r}; the reports hold {', '.join(measures)}"
            )
        good = found.good_range(measure)
        good = None if good is None else (float(good[0]), float(good[1]))
        better = MEASURES[measure][2] if measure in MEASURES else None
        counts = {}
        current = listed(files)
        for stem, group in found.windows.groupby("stem", sort=True):
            if current is not None and str(stem) not in current:
                continue
            values = group[measure].astype(float) if measure in group else []
            counts[str(stem)] = sum(beyond(_number(v), good, better) for v in values)
        return {"good_range": None if good is None else list(good), "counts": counts}

    @router.get("/sets/{name}/export.zip")
    def export(name: str) -> Response:
        files = sets.files(name)
        found = sets.predicted(files) + sets.predicted(files, QC_SUFFIX)
        if not found:
            raise ApiError(404, f"no predictions in predictions/{name}")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for path in found:
                archive.write(path, path.name)
        return Response(
            buffer.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}.zip"'},
        )

    @router.get("/sets/{name}/outputs")
    def outputs(name: str) -> dict:
        """The files of the set's folder (``predict --out``), read-only: predictions
        first, then the rest; each with the video it belongs to where its name says
        so, and whether that video is still in the set's list."""
        files = sets.files(name, listed=False)
        try:
            current = listed(files)
        except ApiError:  # a list that does not load: membership unknown
            current = None
        return {
            "folder": posix(files.folder),
            "files": output_files(files.folder, current),
        }

    return router


OUTPUT_KINDS = (
    (PREDICTION_SUFFIX, "prediction"),
    (QC_SUFFIX, "report"),
    (".qc.parquet", "report"),
    (".clip.toml", "list"),
)
"""Per-video files of a set's folder, by suffix: what ``predict`` writes (with
``--quality-control``, and ``--video``'s one-clip list)."""


def output_files(folder: Path, current: set[str] | None) -> list[dict]:
    """The contract's ``OutputFile`` for each file of *folder* (not hidden, not a
    folder, no recursion): predictions, reports, ``predictions.json``, the lists,
    then anything else, each by name. *current*
    is the stems of the set's list (None: unknown)."""
    from datetime import UTC, datetime

    found = []
    for path in folder.iterdir():
        if path.name.startswith(".") or not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        kind, stem = "other", None
        for suffix, named in OUTPUT_KINDS:
            if path.name.endswith(suffix) and len(path.name) > len(suffix):
                kind, stem = named, path.name[: -len(suffix)]
                break
        else:
            if path.name in (SETTINGS, VIDEO_LIST, CROPS):
                kind = "settings" if path.name == SETTINGS else "list"
        found.append(
            {
                "name": path.name,
                "kind": kind,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
                "stem": stem,
                "listed": None if stem is None or current is None else stem in current,
            }
        )
    rank = {"prediction": 0, "report": 1, "settings": 2, "list": 3, "other": 4}
    found.sort(key=lambda f: (rank[f["kind"]], f["name"].lower()))
    return found

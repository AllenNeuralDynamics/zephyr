"""The Train path's clip lists: ``<project>/<name>.toml``, made without a network.

A list is what ``clips scan`` makes without
``--checkpoint``: each video with its session (``group``), timestamps and sensor
file, on a frame size chosen when it is made. Its crops are placed here (one :class:`~zephyr.annotate.BoxState` per list, under a lock,
every change saved to the list), but nothing is fixed by a network: the crop size and
the frame ("Downsample to") are free. Its text is read and saved as a Measure set's
list is.
"""

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Query, Response
from pydantic import BaseModel, Field, ValidationError

from ..annotate import (
    BoxState,
    Recording,
    downsample,
    frame_path,
    load_recording_frames,
    missing_frames,
    open_state,
    recordings_of,
)
from ..config import ClipList, Derive, canonical
from ..signal import BREATHING_SIGNAL_COLUMN, TIME_COLUMN
from .command import Job
from .files import checked_path, recording_files
from .measure import (
    NAME,
    OneClip,
    _png,
    _stamp,
    checked_glob,
    checked_one_clip,
    checked_table,
    key_of,
    list_version,
    plain_name,
    recording_of,
    table_span,
)
from .project import Project, preview_scan
from .state import ApiError, AppState, posix

STEP = 8
"""Pixels the crop grows or shrinks by (``[ ]`` and -/+)."""
MIN_BOX = 16
"""The smallest crop (``BoxState.resize``)."""
DIVISORS = (("native", 1), ("1/2", 2), ("1/3", 3), ("1/4", 4))
"""The frame sizes offered: the videos' own, halved, a third, a quarter."""
MAX_TEXT = 8 * 1024 * 1024
"""The longest clip list the editor saves, in characters."""


def list_name(name: str) -> str:
    """A list's name: its file ``<name>.toml`` at the project's root."""
    return plain_name(name, "list name")


def add_in_one_write(
    path: Path, batches: list[tuple[list[Path], bool]], rate: float | None
) -> None:
    """Append each batch's videos to the list *path* (``unlabelled`` or not) in one
    write: every batch goes into a copy beside it, which replaces the list only when
    all went in, so a failure leaves the list as it was. Call under the list's lock."""
    from ..clips import update_clip_list

    draft = path.with_name(f".{path.name}.adding.tmp")  # beside it: same relative paths
    shutil.copy2(path, draft)
    try:
        for videos, unlabelled in batches:
            if videos:
                update_clip_list(
                    draft, add=videos, unlabelled=unlabelled, frame_rate=rate
                )
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def frame_choices(native: tuple[int, int] | None) -> list[dict]:
    """The frame sizes :data:`DIVISORS` give for a video of size *native*."""
    return [
        {
            "label": label,
            "divisor": divisor,
            "size": None
            if native is None
            else [native[0] // divisor, native[1] // divisor],
        }
        for label, divisor in DIVISORS
    ]


def summary(project: Project, path: Path) -> dict:
    """The contract's ``ListSummary`` of the clip list *path*."""
    steps = Project(project.root, clip_list=path).list_steps()
    out = {
        "name": path.stem,
        "path": posix(path),
        "clips": 0,
        "sensed": 0,
        "boxed": 0,
        "groups": 0,
        "error": None,
        "steps": {
            "clips": {"state": steps["Clips"].state, "detail": steps["Clips"].detail},
            "boxes": {"state": steps["Boxes"].state, "detail": steps["Boxes"].detail},
            "labels": {
                "state": steps["Breathing"].state,
                "detail": steps["Breathing"].detail,
            },
        },
    }
    if not NAME.match(path.stem):
        out["error"] = "rename it: the app names lists by letters, digits, . _ -"
    try:
        clips = project.load_list(path).resolve()
    except (ValueError, OSError) as exc:
        out["error"] = str(exc)
        return out
    out |= {
        "clips": len(clips),
        "sensed": sum(c.labelled for c in clips),
        "boxed": sum(c.box is not None for c in clips),
        "groups": len({c.group for c in clips}),
    }
    return out


# ---- request bodies -------------------------------------------------------------------


class Naming(BaseModel):
    """How a folder's files are named: the ``[derive]`` of ``clips scan``."""

    pattern: str = Derive().pattern
    timestamps: str = Derive().timestamps
    thermistor: str = Derive().thermistor


class TrainPreviewBody(Naming):
    folder: str
    glob: str = "*.mp4"


class NewList(Naming):
    name: str
    folder: str
    glob: str = "*.mp4"
    divisor: int | None = Field(default=None, ge=1, le=16)
    """The frame: the first video's size over this (1: its own)."""
    target_size: tuple[int, int] | None = None
    """The frame in pixels, in place of *divisor*."""
    frame_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """Every video on this rate in place of timestamps (``clips scan --frame-rate``)."""


class TextBody(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    version: str
    overwrite: bool = False


class Place(BaseModel):
    cx: float = Field(allow_inf_nan=False)
    cy: float = Field(allow_inf_nan=False)
    part: int = Field(default=0, ge=0)
    """Which clip of the recording is shown (its own box, if it has one, moves)."""


class Size(BaseModel):
    box_size: int | None = Field(default=None, ge=MIN_BOX)
    delta: int | None = None


class Target(BaseModel):
    size: tuple[int, int] | None = None
    divisor: int | None = Field(default=None, ge=1, le=16)


class Flag(BaseModel):
    value: bool
    part: int = Field(default=0, ge=0)


class Settings(BaseModel):
    keys: list[str] = Field(min_length=1, max_length=100_000)
    input_scale: float | None = Field(default=None, ge=0.05, le=16, allow_inf_nan=False)
    frame_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    part: int = Field(default=0, ge=0)


class NewVideos(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=100_000)
    frame_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """The new videos without a timestamps file on this rate (never guessed)."""


class Keys(BaseModel):
    keys: list[str] = Field(min_length=1, max_length=100_000)


class ListClip(OneClip):
    """Add data on a Train list: the recording's session and sensor file too."""

    group: str | None = Field(default=None, max_length=200)
    """Its session (``group``); omitted or blank: the video's stem."""
    thermistor: str | None = None
    """Its breathing sensor (``Time``, ``Signal``), parquet or CSV; none: unlabelled."""


# ---- the lists ------------------------------------------------------------------------


@dataclass
class OpenedBoxes:
    state: BoxState
    stamp: tuple[int, int] | None
    frames: dict


class Lists:
    """The open project's clip lists: a lock and the open crops per list."""

    def __init__(self, state: AppState) -> None:
        self.app = state
        self._guard = threading.Lock()
        self._locks: dict[Path, threading.Lock] = {}
        self._opened: dict[Path, OpenedBoxes] = {}
        # Crops `auto` placed are known in memory only (BoxState.matched): kept here
        # across a reopen (videos added or removed, the list edited) while unmoved.
        self._matched: dict[Path, dict[str, tuple[float, tuple]]] = {}

    @property
    def project(self) -> Project:
        if self.app.project is None:
            raise ApiError(400, "open a project first", "no_project")
        return self.app.project

    def path(self, name: str, *, exists: bool = True) -> Path:
        path = self.project.root / f"{list_name(name)}.toml"
        if exists and not path.is_file():
            raise ApiError(404, f"no clip list {name}.toml in the project")
        return path

    def lock(self, path: Path) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(path.resolve(), threading.Lock())

    def forget(self, path: Path) -> None:
        opened = self._opened.pop(path.resolve(), None)
        if opened is not None:
            self._keep_matched(path, opened)

    def _keep_matched(self, path: Path, opened: OpenedBoxes) -> None:
        state = opened.state
        self._matched[path.resolve()] = {
            key: (score, tuple(state.boxes[key]))
            for key, score in state.matched.items()
            if key in state.boxes
        }

    def load(self, path: Path) -> ClipList:
        try:
            return self.project.load_list(path)
        except (ValueError, OSError) as exc:
            raise ApiError(
                400, f"{path.name} does not load: {exc}", "invalid_list"
            ) from None

    def boxes(self, path: Path) -> OpenedBoxes:
        """The list's crops (call under its lock), read again when the list changed
        on disk. With a frame cached for every clip it opens on those frames alone
        (the videos may be elsewhere)."""
        stamp = _stamp(path)
        cached = self._opened.get(path.resolve())
        if cached and cached.stamp == stamp:
            return cached
        if cached is not None:
            self._keep_matched(path, cached)
        project = self.project
        clips = self.load(path).resolve()
        remote = all(
            frame_path(project.frames_dir, c.video).is_file()
            for c in clips
            if c.video is not None
        )
        try:
            state = open_state(path, project.frames_dir, remote=remote)
        except (SystemExit, ValueError, OSError) as exc:
            raise ApiError(
                400, f"cannot place the crops of {path.name}: {exc}", "not_prepared"
            ) from None
        for key, (score, box) in self._matched.pop(path.resolve(), {}).items():
            if key in state.placed and tuple(state.boxes.get(key, ())) == box:
                state.matched[key] = score
        opened = OpenedBoxes(state, stamp, {})
        self._opened[path.resolve()] = opened
        return opened

    def save(self, path: Path, opened: OpenedBoxes) -> None:
        from ..annotate import save_boxes

        save_boxes(path, opened.state)
        opened.stamp = _stamp(path)

    def recording(self, opened: OpenedBoxes, key: str) -> Recording:
        wanted = recording_of(key)
        for recording in opened.state.recordings:
            if recording.key == wanted:
                return recording
        raise ApiError(404, f"no video {key!r} in this list")

    def frames(self, opened: OpenedBoxes, recording: Recording) -> list[np.ndarray]:
        if recording.key not in opened.frames:
            opened.frames[recording.key] = load_recording_frames(
                recording, self.project.frames_dir
            )
        return opened.frames[recording.key]

    def select(self, opened: OpenedBoxes, recording: Recording, part: int) -> None:
        opened.state.select(recording.key)
        if part >= len(recording.clips):
            raise ApiError(
                400, f"part {part}: the recording has {len(recording.clips)}"
            )
        opened.state.set_part(part)

    def row(self, opened: OpenedBoxes, recording: Recording) -> dict:
        """The contract's ``TrainVideoRow``."""
        state, key = opened.state, recording.key
        clip = recording.clips[0]
        placed = state.is_placed(key)
        auto = placed and key in state.matched
        own = state.frames.get(clip.video)
        has_times = None if clip.timestamps is None else clip.timestamps.is_file()
        box = state.overrides.get(clip.video, state.boxes[key]) if placed else None
        return {
            "key": key_of(key),
            "stem": clip.video.stem,
            "label": recording.label,
            "group": clip.group,
            "video": posix(clip.video),
            "sensor": clip.labelled,
            "placed": placed,
            "by": None if not placed else "auto" if auto else "user",
            "score": state.matched[key] if auto else None,
            "box": None if box is None else [int(v) for v in box],
            "excluded": key in state.excluded,
            "timestamps": has_times,
            "frame_rate": clip.frame_rate,
            "duration": table_span(clip.timestamps, TIME_COLUMN) if has_times else None,
            "frame": None if own is None else [int(v) for v in own],
            "input_scale": round(
                state.frame_of(clip.video)[0] / state.target_size[0], 3
            ),
            "parts": [
                {
                    "stem": c.video.stem,
                    "video": posix(c.video),
                    "own": c.video in state.overrides,
                    "box": [
                        int(v) for v in state.overrides.get(c.video, state.boxes[key])
                    ]
                    if placed or c.video in state.frames
                    else None,
                    "frame": list(state.frame_of(c.video)),
                }
                for c in recording.clips
            ],
        }

    def box_set(self, path: Path, opened: OpenedBoxes) -> dict:
        """The contract's ``BoxSet``."""
        state = opened.state
        done, total = state.progress()
        return {
            "name": path.stem,
            "frame": list(state.target_size),
            "native": list(state.native_size),
            "box_size": state.box_size,
            "step": STEP,
            "min_box": MIN_BOX,
            "divisors": frame_choices(state.native_size),
            "placed": done,
            "total": total,
            "missing": missing_frames(state, self.project.frames_dir),
            "videos": [self.row(opened, r) for r in state.recordings],
        }


def prepare_job(project: Project, path: Path) -> Job:
    """``annotate <list> --prepare``: one frame of each clip, for its crop."""
    argv = [str(path), "--prepare", "--frame-dir", str(project.frames_dir)]
    return Job("annotate", argv, project.root)


def lists_router(state: AppState, lists: Lists) -> APIRouter:
    """The ``/train`` routes of clip lists and their crops."""
    router = APIRouter(prefix="/train")

    @router.post("/preview")
    def preview(body: TrainPreviewBody) -> dict:
        folder = checked_path(body.folder, "folder")
        glob = checked_glob(body.glob)
        if not folder.is_dir():
            raise ApiError(404, f"{folder.as_posix()} is not a folder")
        try:
            derive = Derive(
                pattern=body.pattern,
                timestamps=body.timestamps,
                thermistor=body.thermistor,
            )
            found = preview_scan(folder, glob, derive)
        except (ValidationError, ValueError) as exc:
            raise ApiError(400, f"file names: {exc}", "bad_naming") from None
        native = None
        if found:
            from ..video import probe_size

            try:
                native = list(probe_size(found[0].video))
            except Exception:  # noqa: BLE001 - only the frame sizes go without
                native = None
        return {
            "videos": [
                {
                    "path": posix(f.video),
                    "name": f.video.name,
                    "group": f.group,
                    "has_timestamps": f.timestamps,
                    "has_sensor": f.sensor,
                }
                for f in found
            ],
            "groups": len({f.group for f in found if f.group is not None}),
            "native": native,
            "frames": frame_choices(None if native is None else tuple(native)),
        }

    @router.post("/lists")
    def create(body: NewList) -> dict:
        project = lists.project
        path = lists.path(body.name, exists=False)
        folder = checked_path(body.folder, "folder")
        glob = checked_glob(body.glob)
        if not folder.is_dir():
            raise ApiError(404, f"{folder.as_posix()} is not a folder")
        try:
            derive = Derive(
                pattern=body.pattern,
                timestamps=body.timestamps,
                thermistor=body.thermistor,
            )
            found = preview_scan(folder, glob, derive)
        except (ValidationError, ValueError) as exc:
            raise ApiError(400, f"file names: {exc}", "bad_naming") from None
        if not found:
            raise ApiError(400, f"no videos match {glob} in {folder.as_posix()}")
        unmatched = [f.video.name for f in found if f.group is None]
        if unmatched:
            raise ApiError(
                400,
                f"{len(unmatched)} name(s) do not match the pattern: "
                + ", ".join(unmatched[:10]),
                "bad_naming",
                videos=unmatched,
            )
        unsensed = [f.video.name for f in found if not f.sensor]
        if unsensed:
            # ``clips scan`` refuses a video without its breathing file (``--unlabelled``
            # would mark every one and drop ``[events]``): say it before the job.
            raise ApiError(
                400,
                f"{len(unsensed)} video(s) have no breathing file; make the list of "
                "those with one (narrow the files), then add the others: "
                + ", ".join(unsensed[:10]),
                "no_sensor",
                videos=unsensed,
            )
        lacking = [f.video.name for f in found if not f.timestamps]
        if lacking and body.frame_rate is None:
            raise ApiError(
                400,
                f"{len(lacking)} video(s) have no timestamps file; give their frames "
                f"per second: {', '.join(lacking[:10])}",
                "no_timestamps",
                videos=lacking,
            )
        with lists.lock(path):
            if path.exists():
                raise ApiError(
                    409, f"{path.name} exists: choose another name", "list_exists"
                )
            argv = ["scan", str(folder), "--glob", glob, "-o", str(path)]
            size = body.target_size
            if size is None and body.divisor not in (None, 1):
                from ..video import probe_size

                try:
                    native = probe_size(found[0].video)
                except Exception as exc:  # noqa: BLE001 - said to the user
                    raise ApiError(400, f"cannot read the frame size: {exc}") from None
                size = (native[0] // body.divisor, native[1] // body.divisor)
            if size is not None:
                if min(size) < MIN_BOX:
                    raise ApiError(400, f"frame {size}: at least {MIN_BOX} pixels")
                argv += ["--target-size", str(size[0]), str(size[1])]
            defaults = Derive()
            for flag, value, default in (
                ("--pattern", body.pattern, defaults.pattern),
                ("--timestamps", body.timestamps, defaults.timestamps),
                ("--thermistor", body.thermistor, defaults.thermistor),
            ):
                if value != default:
                    argv += [flag, value]
            if body.frame_rate is not None:
                argv += ["--frame-rate", repr(float(body.frame_rate))]
            sensed = sum(f.sensor for f in found)
            state.log.add(
                "app",
                f"Made the clip list {path.name}: {len(found)} video(s) in "
                f"{len({f.group for f in found})} session(s), {sensed} with a sensor",
            )
            record = state.jobs.submit(
                [Job("clips", argv, project.root), prepare_job(project, path)],
                f"Reading the videos of {path.stem}",
            )
        return {"job": record.to_json()}

    @router.get("/lists/{name}/list")
    def read_text(name: str) -> dict:
        path = lists.path(name)
        with lists.lock(path):
            data = path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ApiError(400, f"{path.name} is not UTF-8") from None
        return {"text": text, "version": list_version(data)}

    @router.put("/lists/{name}/list")
    def save_text(name: str, body: TextBody) -> dict:
        """Save the list from text: loaded first (an invalid one is refused with
        the loader's message, nothing replaced), not over a change on disk unless
        *overwrite*, written atomically; a frame of each new video is cached."""
        project = lists.project
        path = lists.path(name)
        data = body.text.encode("utf-8")
        with lists.lock(path):
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            try:
                try:
                    clips = project.load_list(part).resolve()
                except (ValueError, OSError) as exc:
                    why = str(exc).replace(str(part.resolve()), path.name)
                    raise ApiError(
                        400, f"{path.name} is not saved: {why}", "invalid_list"
                    ) from None
                current = path.read_bytes()
                if list_version(current) != body.version and not body.overwrite:
                    raise ApiError(
                        409,
                        f"{path.name} changed on disk since it was read",
                        "list_changed",
                        version=list_version(current),
                    )
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
            lists.forget(path)
            state.log.add(
                "app",
                f"Saved {path.name} from the editor: {len(clips)} clip(s)"
                + (" (over a change on disk)" if body.overwrite else ""),
            )
            unready = [
                c
                for c in clips
                if c.video is not None
                and not frame_path(project.frames_dir, c.video).exists()
            ]
            record = None
            if unready:
                record = state.jobs.submit(
                    [prepare_job(project, path)], f"Reading the videos of {path.stem}"
                )
        return {
            "text": body.text,
            "version": list_version(data),
            "outdated": [],
            "job": None if record is None else record.to_json(),
        }

    @router.post("/lists/{name}/videos")
    def add_videos(name: str, body: NewVideos) -> dict:
        """Add videos to the list (named by its ``[derive]``, as ``clips scan``
        lists them), then cache a frame of each for its crop."""
        project = lists.project
        path = lists.path(name)
        videos = [checked_path(p, "video") for p in body.paths]
        missing = [v.as_posix() for v in videos if not v.is_file()]
        if missing:
            raise ApiError(404, f"no video file {', '.join(missing[:10])}")
        with lists.lock(path):
            clip_list = lists.load(path)
            listed = {
                canonical(c.video.resolve())
                for c in clip_list.resolve(include_excluded=True)
                if c.video is not None
            }
            new = list(
                dict.fromkeys(
                    v.resolve() for v in videos if canonical(v.resolve()) not in listed
                )
            )
            if not new:
                raise ApiError(400, f"every video given is in {path.name} already")
            derive = clip_list.derive
            unmatched = [v.name for v in new if derive.fields(v) is None]
            if unmatched:
                raise ApiError(
                    400,
                    f"{len(unmatched)} name(s) do not match the list's pattern: "
                    + ", ".join(unmatched[:10]),
                    "bad_naming",
                    videos=unmatched,
                )
            lacking = [
                v.name
                for v in new
                if not (
                    v.parent / derive.timestamps.format(**derive.fields(v))
                ).is_file()
            ]
            if lacking and body.frame_rate is None:
                raise ApiError(
                    400,
                    f"{len(lacking)} video(s) have no timestamps file; give their "
                    f"frames per second: {', '.join(lacking[:10])}",
                    "no_timestamps",
                    videos=lacking,
                )
            # A video without its breathing file goes in unlabelled (``thermistor =
            # false``), as ``clips scan`` writes it; the rate, given, is every new one's.
            sensed = [
                v
                for v in new
                if (v.parent / derive.thermistor.format(**derive.fields(v))).is_file()
            ]
            rate = body.frame_rate if lacking else None
            try:
                add_in_one_write(
                    path,
                    [(sensed, False), ([v for v in new if v not in sensed], True)],
                    rate,
                )
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            lists.forget(path)
            state.log.add(
                "app",
                f"Added {len(new)} video(s) to {path.name}: "
                + ", ".join(v.name for v in new[:10])
                + (f" and {len(new) - 10} more" if len(new) > 10 else ""),
            )
            record = state.jobs.submit(
                [prepare_job(project, path)], f"Reading the videos added to {path.stem}"
            )
        return {"job": record.to_json()}

    @router.get("/lists/{name}/recording")
    def recording_of_video(name: str, path: str) -> dict:
        """What Add data prefills on picking *path*: its stated frame rate, and its
        timestamps and sensor files found by the list's naming or the defaults."""
        video = checked_path(path, "video")
        list_path = lists.path(name)
        try:
            derive = lists.load(list_path).derive
        except ApiError:  # a list that does not load: the defaults still apply
            derive = Derive()
        return recording_files(video, derive, sensor=True)

    @router.post("/lists/{name}/clip")
    def add_clip(name: str, body: ListClip) -> dict:
        """Add data: one recording by its files, whatever its name: its session,
        sensor (or none: ``thermistor = false``, as Add videos writes one without),
        timestamps or frame rate, all written explicitly; then cache a frame of it."""
        from ..clips import add_clip as write_clip

        project = lists.project
        path = lists.path(name)
        with lists.lock(path):
            clip_list = lists.load(path)
            video, stamps, rate = checked_one_clip(body, clip_list, path.name)
            sensor = None
            if body.thermistor is not None:
                sensor = checked_table(
                    body.thermistor, "sensor", [TIME_COLUMN, BREATHING_SIGNAL_COLUMN]
                ).resolve()
            group = (body.group or "").strip() or video.stem
            try:
                write_clip(
                    path,
                    video,
                    group=group,
                    thermistor=sensor,
                    timestamps=stamps,
                    frame_rate=rate,
                )
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            lists.forget(path)
            state.log.add(
                "app",
                f"Added {video.name} to {path.name} by its files: session {group}, "
                + (f"sensor {sensor.name}" if sensor else "no sensor")
                + (f", {rate:g} frames per second" if rate is not None else ""),
            )
            record = state.jobs.submit(
                [prepare_job(project, path)], f"Reading the videos added to {path.stem}"
            )
        return {"job": record.to_json()}

    @router.post("/lists/{name}/videos/remove")
    def remove_videos(name: str, body: Keys) -> dict:
        """Take recordings out of the list in one write (every part of each); the
        video files are never touched. A list keeps one recording at least."""
        path = lists.path(name)
        wanted = {recording_of(k): k for k in dict.fromkeys(body.keys)}
        with lists.lock(path):
            clips = lists.load(path).resolve(include_excluded=True)
            recordings = recordings_of([c for c in clips if c.video is not None])
            found = [r for r in recordings if r.key in wanted]
            unknown = set(wanted) - {r.key for r in found}
            if unknown:
                shown = ", ".join(sorted(wanted[k] for k in unknown))
                raise ApiError(404, f"no video {shown} in {path.name}")
            if len(found) == len(recordings):
                raise ApiError(400, f"{path.name} keeps one video at least")
            gone = {clip.video for r in found for clip in r.clips}
            from ..clips import update_clip_list

            try:
                update_clip_list(path, remove=gone)
            except ValueError as exc:
                raise ApiError(400, f"the list is unchanged: {exc}") from None
            lists.forget(path)
            names = sorted(v.name for v in gone)
            state.log.add(
                "app",
                f"Took {', '.join(names[:10])}"
                + (f" and {len(names) - 10} more" if len(names) > 10 else "")
                + f" out of {path.name} (the files are kept)",
            )
            return lists.box_set(path, lists.boxes(path))

    @router.post("/lists/{name}/check")
    def check(name: str) -> dict:
        path = lists.path(name)
        record = state.jobs.submit(
            [Job("clips", ["check", str(path)], lists.project.root)],
            f"Checking the files of {path.stem}",
        )
        return {"job": record.to_json()}

    @router.get("/lists/{name}/groups")
    def groups(name: str) -> dict:
        """The list's sessions in use, in file order, with how many clips each has,
        how many with a sensor, and how many are marked exclude (not in use)."""
        path = lists.path(name)
        clip_list = lists.load(path)
        everything = clip_list.resolve(include_excluded=True)
        used = {c.source for c in clip_list.resolve()}
        out: dict[str, dict] = {}
        for clip in everything:
            row = out.setdefault(
                clip.group,
                {"name": clip.group, "clips": 0, "sensed": 0, "excluded": 0},
            )
            if clip.source in used:
                row["clips"] += 1
                row["sensed"] += int(clip.labelled)
            else:
                row["excluded"] += 1
        return {"list": path.stem, "groups": [g for g in out.values() if g["clips"]]}

    # ---- crops -----------------------------------------------------------------------

    @router.get("/lists/{name}/boxes")
    def get_boxes(name: str) -> dict:
        path = lists.path(name)
        with lists.lock(path):
            return lists.box_set(path, lists.boxes(path))

    @router.post("/lists/{name}/frames/prepare")
    def prepare(name: str) -> dict:
        path = lists.path(name)
        record = state.jobs.submit(
            [prepare_job(lists.project, path)], f"Reading the videos of {path.stem}"
        )
        return {"job": record.to_json()}

    @router.get("/lists/{name}/frames/{key}.png")
    def frame(name: str, key: str, part: int = Query(0, ge=0)) -> Response:
        path = lists.path(name)
        with lists.lock(path):
            opened = lists.boxes(path)
            recording = lists.recording(opened, key)
            if part >= len(recording.clips):
                raise ApiError(404, f"no part {part} of {recording.label}")
            frames = lists.frames(opened, recording)
            video = recording.clips[part].video
            target = opened.state.frame_of(video)
        if len(frames) <= part:
            raise ApiError(404, f"no cached frame of {video.name}")
        return _png(downsample(frames[part], target))

    def change(name: str, key: str | None, part: int, what: str, act) -> dict:
        """Apply *act(state)* to the list's crops (on *key*'s recording and *part*
        when given), save the list and log *what*; the ``BoxSet``."""
        path = lists.path(name)
        with lists.lock(path):
            opened = lists.boxes(path)
            label = ""
            if key is not None:
                recording = lists.recording(opened, key)
                lists.select(opened, recording, part)
                label = f" of {recording.label}"
            act(opened)
            lists.save(path, opened)
            state.log.add("app", f"{what}{label} in {path.name}")
            return lists.box_set(path, opened)

    @router.put("/lists/{name}/boxes/{key}")
    def place(name: str, key: str, body: Place) -> dict:
        return change(
            name,
            key,
            body.part,
            "Placed the crop",
            lambda o: o.state.place(body.cx, body.cy),
        )

    @router.delete("/lists/{name}/boxes/{key}")
    def remove(name: str, key: str, part: int = Query(0, ge=0)) -> dict:
        return change(name, key, part, "Removed the crop", lambda o: o.state.reset())

    @router.post("/lists/{name}/boxes/{key}/exclude")
    def exclude(name: str, key: str, body: Flag) -> dict:
        def act(opened: OpenedBoxes) -> None:
            if (opened.state.key in opened.state.excluded) != body.value:
                opened.state.toggle_exclude()

        word = "Excluded" if body.value else "Used again"
        return change(name, key, 0, f"{word} the recording", act)

    @router.post("/lists/{name}/boxes/{key}/copy-previous")
    def copy_previous(name: str, key: str) -> dict:
        return change(
            name,
            key,
            0,
            "Copied the previous crop",
            lambda o: o.state.copy_previous(),
        )

    @router.post("/lists/{name}/boxes/{key}/own")
    def own(name: str, key: str, body: Flag) -> dict:
        def act(opened: OpenedBoxes) -> None:
            if opened.state.has_override != body.value:
                opened.state.toggle_override()

        word = "Gave a crop of its own to" if body.value else "Dropped the own crop"
        return change(name, key, body.part, word + f" part {body.part}", act)

    @router.post("/lists/{name}/boxes/auto")
    def auto(name: str) -> dict:
        path = lists.path(name)
        with lists.lock(path):
            opened = lists.boxes(path)
            before = set(opened.state.matched)
            try:
                scores = opened.state.auto(lambda r: lists.frames(opened, r))
            except ValueError as exc:
                raise ApiError(400, str(exc)) from None
            lists.save(path, opened)
            new = [s for k, s in opened.state.matched.items() if k not in before]
            state.log.add(
                "app",
                f"Auto placed {len(new)} of {len(scores)} crop(s) in {path.name}"
                + (f"; lowest match {min(new):.2f}" if new else ""),
            )
            return lists.box_set(path, opened)

    @router.post("/lists/{name}/boxes/size")
    def size(name: str, body: Size) -> dict:
        if (body.box_size is None) == (body.delta is None):
            raise ApiError(400, "give box_size or delta")

        def act(opened: OpenedBoxes) -> None:
            delta = body.delta
            if delta is None:
                delta = body.box_size - opened.state.box_size
            opened.state.resize(delta)

        return change(name, None, 0, "Resized the crops", act)

    @router.post("/lists/{name}/boxes/target")
    def target(name: str, body: Target) -> dict:
        if (body.size is None) == (body.divisor is None):
            raise ApiError(400, "give size or divisor")

        def act(opened: OpenedBoxes) -> None:
            if body.size is not None:
                opened.state.set_target(*body.size)
            else:
                native = opened.state.native_size
                opened.state.set_target(
                    native[0] // body.divisor, native[1] // body.divisor
                )

        return change(name, None, 0, "Changed the frame", act)

    @router.post("/lists/{name}/videos/settings")
    def settings(name: str, body: Settings) -> dict:
        given = body.model_fields_set
        if not given & {"input_scale", "frame_rate"}:
            raise ApiError(400, "give input_scale or frame_rate")
        if "input_scale" in given and body.input_scale is None:
            raise ApiError(400, "input_scale: give a number (1: the list's frame)")
        path = lists.path(name)
        with lists.lock(path):
            opened = lists.boxes(path)
            chosen = [lists.recording(opened, k) for k in dict.fromkeys(body.keys)]
            if "frame_rate" in given:
                from ..clips import update_clip_list

                videos = {c.video for r in chosen for c in r.clips}
                try:
                    update_clip_list(path, rates={v: body.frame_rate for v in videos})
                except ValueError as exc:
                    raise ApiError(400, f"the list is unchanged: {exc}") from None
                lists.forget(path)
                opened = lists.boxes(path)
                chosen = [lists.recording(opened, key_of(r.key)) for r in chosen]
            if body.input_scale is not None:
                boxes = opened.state
                for recording in chosen:
                    was = boxes.is_placed(recording.key)
                    lists.select(
                        opened, recording, min(body.part, len(recording.clips) - 1)
                    )
                    boxes.set_input_scale(body.input_scale)
                    if not was:
                        boxes.placed.discard(recording.key)
                lists.save(path, opened)
            state.log.add(
                "app", f"Changed the settings of {len(chosen)} video(s) of {path.name}"
            )
            return lists.box_set(path, opened)

    return router

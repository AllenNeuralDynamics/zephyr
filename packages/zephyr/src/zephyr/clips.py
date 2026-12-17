"""Writing and checking clip lists: ``zephyr clips scan``, ``zephyr clips check``,
``zephyr clips frame`` and the box write-back annotate uses.

A clip list is a human-edited TOML file (see :mod:`zephyr.config`), written with
``tomlkit``, which keeps comments, ordering and layout across rewrites.  Scanning writes
the minimum (the videos, and ``[derive]`` for names other than the default); ``check``
reads every file a list names and reports, per clip, what would be refused.

CLI
---
    zephyr clips scan data/my-rig --glob 'video_face_*.mp4' -o list.toml   # default names
    zephyr clips scan data --glob '*.mp4' -o list.toml --pattern '(?P<group>.+)'
        --timestamps '{stem}_times.csv' --thermistor '{stem}_breath.parquet'
    zephyr clips scan other/videos --glob '*.mp4' -o predict.toml --checkpoint best.pt
        [--frame-rate 240]   # no timestamps: frame i at i / 240 s
    zephyr clips check examples/clips.toml [--json report.json]
    zephyr clips frame list.toml --input-scale 2 --match SideCamera   # own frames
"""

import argparse
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import tomlkit

from .config import ClipList, Derive, EventsSource, ResolvedClip, load
from .signal import BREATHING_SIGNAL_COLUMN, TIME_COLUMN, read_table
from .video import Box, count_frames, probe_size

SENSOR_MIN_HZ = 80.0
"""The breathing signal is low-passed at 40 Hz at its own rate, which needs more than
twice that (:func:`zephyr.signal.filter_sniff_signal`)."""
SCAN_EVENTS = EventsSource(
    method="adaptive_prominence",
    params={
        "highpass_hz": 1.0,
        "distance_s": 0.05,
        "prominence_frac": 0.2,
        "window_s": 1.5,
    },
)
"""The detector a scanned list's ``[events]`` starts with: the corpus's, tuned on the
ephys sessions. Lists without ``[events]`` keep ``peak_detection``."""


def natural_key(path: Path) -> list[int | str]:
    """Sort key putting ``part_2`` before ``part_10``."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def _relative(path: Path, base: Path) -> str:
    """*path* relative to *base*, or absolute where none exists (another drive)."""
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def _events_table(source: EventsSource):
    """A list's ``[events]`` table for *source*."""
    table = tomlkit.table()
    table.add("method", source.method)
    if source.params:
        params = tomlkit.inline_table()
        params.update(source.params)
        table.add("params", params)
    return table


def scan(
    directory: Path,
    patterns: list[str],
    out: Path,
    *,
    target_size: tuple[int, int] | None = None,
    unlabelled: bool = False,
    derive: Derive | None = None,
    recipe: dict | None = None,
    note: str | None = None,
    frame_rate: float | None = None,
) -> None:
    """Write a clip list of the videos in *directory* matching any of *patterns*.

    *target_size* defaults to the first video's native size, and *recipe* (a whole
    ``[preprocess]``, e.g. a checkpoint's) replaces it, its videos then named by
    absolute path; *derive*, unless it is the
    default naming, is written as the list's ``[derive]``, and a labelled list's
    ``[events]`` is :data:`SCAN_EVENTS`; *note* is a comment at the top. With
    *frame_rate* every video has it instead of timestamps.  The list is
    validated before it is written, so a scan that would produce an unloadable file
    (say, thermistors that do not exist) fails instead of leaving it behind.
    """
    out = out.resolve()
    found = {
        video
        for pattern in patterns
        for video in Path(directory).resolve().glob(pattern)
    }
    videos = sorted(found, key=natural_key)
    if not videos:
        raise SystemExit(f"no videos match {patterns} in {directory}")
    recipe_given = recipe is not None
    if recipe is None:
        recipe = {"target_size": list(target_size or probe_size(videos[0]))}
    target_size = tuple(recipe["target_size"])

    doc = tomlkit.document()
    doc.add(tomlkit.comment("Clip list written by `zephyr clips scan`."))
    doc.add(
        tomlkit.comment(
            "Only the videos are listed; timestamps, thermistor and group are "
            "derived from each file name (see [derive] in zephyr.config)."
        )
    )
    if note:
        doc.add(tomlkit.comment(note))
    preprocess = tomlkit.table()
    for key, value in recipe.items():
        preprocess.add(key, list(value) if isinstance(value, list | tuple) else value)
    doc.add("preprocess", preprocess)
    if not unlabelled:
        doc.add("events", _events_table(SCAN_EVENTS))
    if derive is not None and derive != Derive():
        table = tomlkit.table()
        for name, value in derive.model_dump(exclude_defaults=True).items():
            table.add(name, value)
        doc.add("derive", table)
    clips = tomlkit.aot()
    for video in videos:
        entry = tomlkit.table()
        # A list for a checkpoint names videos from anywhere: absolute, so it can move.
        where = video.as_posix() if recipe_given else _relative(video, out.parent)
        entry.add("video", where)
        if frame_rate is not None:
            entry.add("frame_rate", frame_rate)
        if unlabelled:
            entry.add("thermistor", False)
        clips.append(entry)
    doc.add("clip", clips)

    try:
        ClipList.model_validate(doc.unwrap(), context={"base": out.parent})
    except ValueError as exc:
        hint = "" if unlabelled else "  (clips with no thermistor need --unlabelled)"
        raise SystemExit(f"the scanned list does not validate{hint}:\n{exc}") from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tomlkit.dumps(doc))
    print(f"wrote {out}: {len(videos)} clips, target {target_size[0]}x{target_size[1]}")


def write_boxes(
    path: Path,
    boxes: dict[Path, Box],
    target_size: tuple[int, int] | None = None,
    *,
    frames: dict[Path, tuple[int, int] | None] | None = None,
    clear: set[Path] = frozenset(),
    exclude: set[Path] = frozenset(),
    restore: set[Path] = frozenset(),
) -> None:
    """Write ``box =`` entries (and optionally ``target_size``) back into *path*, set
    each *frames* video's own ``frame`` (``None`` removes it), remove the box of every
    *clear* video, mark every *exclude* video ``selection = "exclude"`` and take that
    mark off every *restore* video.

    Only those keys are touched, so comments, ordering and every other field of
    the hand-edited file survive.  Videos are keyed by resolved path.
    """
    path = path.resolve()
    doc, videos = _boxed_list(path)
    if target_size is not None:
        doc["preprocess"]["target_size"] = list(target_size)
    for entry, video in videos:
        if video in (frames or {}):
            if frames[video] is not None:
                entry["frame"] = list(frames[video])
            elif "frame" in entry:
                del entry["frame"]
        if video in boxes:
            entry["box"] = list(boxes[video])
        elif video in clear and "box" in entry:
            del entry["box"]
        if video in exclude:
            entry["selection"] = "exclude"
        elif video in restore and entry.get("selection") == "exclude":
            del entry["selection"]
    try:
        path.write_text(tomlkit.dumps(doc))
    finally:
        _BOXED.pop(path, None)
    _BOXED[path] = (_stamp(path), doc, videos)


_BOXED: dict[Path, tuple] = {}
"""The list :func:`write_boxes` last wrote, parsed, with its file's stamp: the Boxes
page saves after every key, and parsing a list of a thousand clips takes most of a
second."""


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _boxed_list(path: Path) -> tuple:
    """*path* parsed, with each boxable entry and its resolved video; re-read whenever
    the file changed since :func:`write_boxes` wrote it."""
    cached = _BOXED.get(path)
    if cached is not None and cached[0] == _stamp(path):
        return cached[1], cached[2]
    doc = tomlkit.parse(path.read_text())
    videos = [
        (entry, (path.parent / str(entry["video"])).resolve())
        for entry in doc["clip"]
        if "video" in entry  # thermistor only: never boxed
    ]
    return doc, videos


def scaled_frame(target: tuple[int, int], scale: float) -> tuple[int, int]:
    """The frame *scale* times the list's *target* size, in whole pixels."""
    if scale <= 0:
        raise ValueError(f"input scale {scale:g} must be above 0")
    return max(1, round(target[0] * scale)), max(1, round(target[1] * scale))


def scale_box(box: Box, old: tuple[int, int], new: tuple[int, int]) -> Box:
    """*box* placed on an *old* frame, moved onto a *new* one: the same part of the
    image, its size in pixels scaled with the frame."""
    rx, ry = new[0] / old[0], new[1] / old[1]
    x, y, w, h = box
    return round(x * rx), round(y * ry), round(w * rx), round(h * ry)


def set_frames(path: Path, scale: float, match: str | None = None) -> int:
    """Give the clips of *path* whose video matches *match* (a regex searched in its
    path as written; every clip without one) the frame *scale* times the list's
    ``target_size``, their boxes carried onto it (:func:`scale_box`); a scale of 1
    removes their own frame. Excluded clips count too. Returns how many changed; the
    list is validated before it is written."""
    path = path.resolve()
    doc = tomlkit.parse(path.read_text())
    target = tuple(doc["preprocess"]["target_size"])
    new = scaled_frame(target, scale)
    pattern = re.compile(match) if match else None
    changed = 0
    for entry in doc["clip"]:
        if "video" not in entry or (
            pattern and not pattern.search(str(entry["video"]))
        ):
            continue
        old = tuple(entry.get("frame", target))
        if old == new:
            continue
        if "box" in entry:
            entry["box"] = list(scale_box(tuple(entry["box"]), old, new))
        if new == target:
            del entry["frame"]
        else:
            entry["frame"] = list(new)
        changed += 1
    ClipList.model_validate(
        doc.unwrap(), context={"base": path.parent, "check_files": False}
    )
    path.write_text(tomlkit.dumps(doc))
    return changed


def update_clip_list(
    path: Path,
    *,
    events: dict[Path, tuple[str, dict[str, float]] | None] | None = None,
    excluded: dict[Path, list[tuple[float, float]]] | None = None,
    included: dict[Path, list[tuple[float, float]]] | None = None,
    selection: dict[Path, str | None] | None = None,
    reviewed: dict[Path, bool] | None = None,
    add: list[Path] | None = None,
    remove: set[Path] | None = None,
    list_events: EventsSource | None = None,
    unlabelled: bool = False,
    frame_rate: float | None = None,
    rates: dict[Path, float | None] | None = None,
) -> None:
    """Edit *path* in place: set each *rates* clip's ``frame_rate`` (``None``
    removes it: the clip's timestamps again); set each clip's ``events = {method, params}`` (keyed
    by resolved source path: the video, or a thermistor-only entry's thermistor;
    ``None`` removes it, so the clip uses the list's), set each clip's ``excluded``
    and ``included`` spans and ``selection`` mark (removing the key when there are
    none, or the clip is accepted), append the *add* videos (``thermistor = false``
    with *unlabelled*, as in a list to predict with; on *frame_rate* instead of
    timestamps if given), delete the *remove* ones and, given *list_events*, set the
    list's ``[events]``.

    Like :func:`write_boxes` this keeps every comment and other field.  The result
    is validated before it is written.
    """
    path = path.resolve()
    doc = tomlkit.parse(path.read_text())
    clips = doc["clip"]
    gone = {Path(v).resolve() for v in (remove or ())}

    def resolved(entry) -> Path:
        """The entry's source: its video, else (thermistor only) its thermistor."""
        source = entry["video"] if "video" in entry else entry["thermistor"]
        return (path.parent / str(source)).resolve()

    for index in reversed(range(len(clips))):
        if resolved(clips[index]) in gone:
            del clips[index]
    present = {resolved(entry) for entry in clips}
    for video in add or []:
        video = Path(video).resolve()
        if video not in present:
            entry = tomlkit.table()
            entry.add("video", _relative(video, path.parent))
            if frame_rate is not None:
                entry.add("frame_rate", frame_rate)
            if unlabelled:
                entry.add("thermistor", False)
            clips.append(entry)
            present.add(video)
    for entry in clips:
        if resolved(entry) in (rates or {}):
            rate = rates[resolved(entry)]
            if rate is not None:
                entry["frame_rate"] = float(rate)
            elif "frame_rate" in entry:
                del entry["frame_rate"]
        good = (included or {}).get(resolved(entry))
        if good is not None:
            if good:
                entry["included"] = [[float(a), float(b)] for a, b in good]
            elif "included" in entry:
                del entry["included"]
        seen = (reviewed or {}).get(resolved(entry))
        if seen:
            entry["reviewed"] = True
        elif seen is not None and "reviewed" in entry:
            del entry["reviewed"]
        chosen = (selection or {}).get(resolved(entry), "unchanged")
        if chosen is None and "selection" in entry:
            del entry["selection"]
        elif chosen in ("include", "exclude"):
            entry["selection"] = chosen
        spans = (excluded or {}).get(resolved(entry))
        if spans is not None:
            if spans:
                entry["excluded"] = [[float(a), float(b)] for a, b in spans]
            elif "excluded" in entry:
                del entry["excluded"]
        chosen = (events or {}).get(resolved(entry), "unchanged")
        if chosen is None and "events" in entry:
            del entry["events"]
        if chosen is None or chosen == "unchanged":
            continue
        method, params = chosen
        inline = tomlkit.inline_table()
        inline["method"] = method
        if params:
            inline["params"] = tomlkit.inline_table()
            inline["params"].update({k: float(v) for k, v in params.items()})
        entry["events"] = inline
    if list_events is not None:
        doc["events"] = _events_table(list_events)
    ClipList.model_validate(doc.unwrap(), context={"base": path.parent})
    path.write_text(tomlkit.dumps(doc))


def add_clip(
    path: Path,
    video: Path,
    *,
    group: str,
    thermistor: Path | None,
    timestamps: Path | None = None,
    frame_rate: float | None = None,
) -> None:
    """Append one ``[[clip]]`` to the list *path* with every field explicit (nothing
    derived from its name): its *video*, *group*, *thermistor* (``false`` when
    ``None``) and *timestamps* or *frame_rate* (one of them). The entry goes into a
    copy beside the list, which is loaded as any list is (files not checked) and
    replaces the list only then, so a refused one leaves it as it was. Comments and
    every other entry are kept."""
    if (timestamps is None) == (frame_rate is None):
        raise ValueError(f"{video.name}: give timestamps or a frame rate, one of them")
    path = path.resolve()
    base = path.parent
    doc = tomlkit.parse(path.read_text())
    entry = tomlkit.table()
    entry.add("video", _relative(Path(video).resolve(), base))
    entry.add("group", group)
    if timestamps is not None:
        entry.add("timestamps", _relative(Path(timestamps).resolve(), base))
    else:
        entry.add("frame_rate", float(frame_rate))
    if thermistor is None:
        entry.add("thermistor", False)
    else:
        entry.add("thermistor", _relative(Path(thermistor).resolve(), base))
    doc["clip"].append(entry)
    draft = path.with_name(f".{path.name}.adding.tmp")  # beside it: same relative paths
    try:
        draft.write_text(tomlkit.dumps(doc))
        try:
            load(ClipList, draft, check_files=False).resolve()
        except ValueError as exc:
            raise ValueError(str(exc).replace(str(draft), path.name)) from None
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Checking a list's files
# ---------------------------------------------------------------------------


@dataclass
class ClipCheck:
    """What ``check`` found for one clip: *problems* would stop preprocessing or
    training; *facts* are what was measured (rates, frames, overlap)."""

    name: str
    group: str
    problems: list[str] = field(default_factory=list)
    facts: dict[str, float | int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def _rate(times: np.ndarray) -> float:
    span = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    return (len(times) - 1) / span if span > 0 else 0.0


def _read_times(path: Path, columns: tuple[str, ...], found: "ClipCheck", what: str):
    """The ``Time`` column of parquet or CSV *path*, or ``None`` after noting why
    not (a missing column, a bad cell, a suffix that is neither)."""
    try:
        table = read_table(path, list(columns))
    except Exception as exc:  # noqa: BLE001 - reported per clip
        found.problems.append(f"{what} {path.name} cannot be read: {exc}")
        return None
    times = table[TIME_COLUMN].to_numpy(np.float64)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        found.problems.append(f"{what} {path.name}: Time must increase, row by row")
        return None
    return times


def check_clip(clip: ResolvedClip, select_fs: float) -> ClipCheck:
    """Read *clip*'s files and say what preprocessing or training would refuse."""
    found = ClipCheck(clip.name, clip.group)
    files = (
        ("video", clip.video),
        ("timestamps", clip.timestamps),
        ("thermistor", clip.thermistor),
    )
    found.problems += [
        f"{what} {path} does not exist"
        for what, path in files
        if path is not None and not path.is_file()
    ]
    video_times = None
    if clip.timestamps is not None and clip.timestamps.is_file():
        video_times = _read_times(clip.timestamps, (TIME_COLUMN,), found, "timestamps")
    if clip.frame_rate is not None and clip.video is not None and clip.video.is_file():
        try:
            frames = count_frames(clip.video)
        except (subprocess.CalledProcessError, ValueError):
            found.problems.append(f"video {clip.video.name} cannot be read")
        else:  # its times are i / frame_rate: nothing to compare the count against
            found.facts |= {
                "frames": frames,
                "camera_hz": clip.frame_rate,
                "duration_s": round((frames - 1) / clip.frame_rate, 2),
            }
            if clip.frame_rate < select_fs:
                found.problems.append(
                    f"frame_rate {clip.frame_rate:g} Hz is below select_fs "
                    f"{select_fs:g} Hz"
                )
    if video_times is not None:
        camera_hz = _rate(video_times)
        found.facts |= {
            "timestamps": len(video_times),
            "camera_hz": round(camera_hz, 2),
            "duration_s": round(float(video_times[-1] - video_times[0]), 2),
        }
        if camera_hz < select_fs:
            found.problems.append(
                f"the camera runs at {camera_hz:.1f} Hz, below select_fs "
                f"{select_fs:g} Hz: lower select_fs in [preprocess]"
            )
        if clip.video is not None and clip.video.is_file():
            try:
                frames = count_frames(clip.video)
            except (subprocess.CalledProcessError, ValueError):
                found.problems.append(f"video {clip.video.name} cannot be read")
            else:
                found.facts["frames"] = frames
                if frames != len(video_times):
                    found.problems.append(
                        f"the video has {frames} frames but its timestamps "
                        f"{len(video_times)} rows: one row per frame is needed"
                    )
    if clip.thermistor is not None and clip.thermistor.is_file():
        sensor = _read_times(
            clip.thermistor, (TIME_COLUMN, BREATHING_SIGNAL_COLUMN), found, "thermistor"
        )
        if sensor is not None:
            sensor_hz = _rate(sensor)
            found.facts["sensor_hz"] = round(sensor_hz, 1)
            if sensor_hz <= SENSOR_MIN_HZ:
                found.problems.append(
                    f"the breathing sensor is sampled at {sensor_hz:.1f} Hz; it "
                    f"needs more than {SENSOR_MIN_HZ:g} Hz"
                )
            if video_times is not None:
                overlap = min(sensor[-1], video_times[-1]) - max(
                    sensor[0], video_times[0]
                )
                found.facts["overlap_s"] = round(float(max(overlap, 0.0)), 2)
                if overlap <= 0:
                    found.problems.append(
                        "the sensor and the video share no time: are both Time "
                        "columns on the same clock?"
                    )
    if clip.video is not None and clip.box is None:
        found.problems.append("no crop box: place one in `zephyr app` (Snout)")
    return found


def check(path: Path) -> list[ClipCheck]:
    """Check every clip in use of the list at *path*.  The list itself must load; its
    files need not exist (a missing one is reported on its clip)."""
    clip_list = load(ClipList, path, check_files=False)
    select_fs = clip_list.preprocess.select_fs
    return [check_clip(clip, select_fs) for clip in clip_list.resolve()]


def print_checks(checks: list[ClipCheck]) -> None:
    for c in checks:
        facts = "  ".join(f"{k} {v}" for k, v in c.facts.items())
        print(f"{'ok ' if c.ok else 'BAD'} {c.name}  [{c.group}]  {facts}")
        for problem in c.problems:
            print(f"      - {problem}")
    bad = sum(not c.ok for c in checks)
    print(f"{len(checks) - bad} of {len(checks)} clip(s) ok")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create and maintain clip lists.")
    sub = parser.add_subparsers(dest="command", required=True)
    scan_parser = sub.add_parser("scan", help="List the videos in a directory.")
    scan_parser.add_argument("directory", type=Path)
    scan_parser.add_argument(
        "--glob",
        action="append",
        required=True,
        help="Video file pattern, e.g. 'video_face_*.mp4'; repeat to combine.",
    )
    scan_parser.add_argument("-o", "--out", type=Path, required=True)
    scan_parser.add_argument(
        "--target-size",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        help="Working frame size; defaults to the first video's native size.",
    )
    scan_parser.add_argument(
        "--unlabelled",
        action="store_true",
        help="Mark every clip `thermistor = false` (inference only).",
    )
    scan_parser.add_argument(
        "--pattern", help="[derive] pattern: a regex over the video stem with a group."
    )
    scan_parser.add_argument(
        "--timestamps", help="[derive] timestamps template (.parquet or .csv)."
    )
    scan_parser.add_argument(
        "--frame-rate",
        type=float,
        metavar="HZ",
        help="The videos have no timestamps: frame i is at i / HZ s (each clip's "
        "frame_rate; assumes no dropped frames).",
    )
    scan_parser.add_argument(
        "--thermistor", help="[derive] thermistor template (.parquet or .csv)."
    )
    scan_parser.add_argument(
        "--checkpoint",
        type=Path,
        help="A list to predict with this network: no sensor (--unlabelled), its "
        "[preprocess], and each video its own group unless --pattern says otherwise.",
    )
    check_parser = sub.add_parser(
        "check", help="Read every file of a list and report what would be refused."
    )
    check_parser.add_argument("clips", type=Path)
    check_parser.add_argument("--json", type=Path, help="Also write the report here.")
    frame_parser = sub.add_parser(
        "frame",
        help="Give clips their own frame: the list's target_size times --input-scale, "
        "their boxes carried onto it (the same part of the image, scaled in pixels).",
    )
    frame_parser.add_argument("clips", type=Path)
    frame_parser.add_argument(
        "--input-scale",
        type=float,
        required=True,
        metavar="N",
        help="Times the list's target_size (2: twice the pixels; 1: the list's again).",
    )
    frame_parser.add_argument(
        "--match", help="Only clips whose video path matches this regex (default: all)."
    )
    if argv is None:
        import sys

        argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if args.command == "frame":
        try:
            changed = set_frames(args.clips, args.input_scale, args.match)
        except (ValueError, re.error) as exc:
            raise SystemExit(f"{args.clips}: {exc}") from None
        print(f"{args.clips}: {changed} clip(s) on {args.input_scale:g}x its frame")
        return
    if args.command == "check":
        try:
            checks = check(args.clips)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        print_checks(checks)
        if args.json:
            args.json.write_text(json.dumps([asdict(c) for c in checks], indent=2))
        if any(not c.ok for c in checks):
            raise SystemExit(1)
        return
    derive = {
        name: value
        for name in ("pattern", "timestamps", "thermistor")
        if (value := getattr(args, name)) is not None
    }
    recipe = note = None
    if args.checkpoint is not None:
        if args.target_size:
            raise SystemExit("--checkpoint sets the frame size; drop --target-size")
        recipe, crop = checkpoint_recipe(args.checkpoint)
        derive.setdefault("pattern", EACH_VIDEO)
        derive.setdefault("thermistor", "{stem}.thermistor.parquet")  # never read
        note = f"For predicting with {args.checkpoint}" + (
            f": every box must be {crop[0]}x{crop[1]}." if crop else "."
        )
    if args.frame_rate is not None and args.timestamps is not None:
        raise SystemExit("--timestamps or --frame-rate, not both")
    try:
        rule = Derive(**derive) if derive else None
    except ValueError as exc:
        raise SystemExit(f"[derive]: {exc}") from None
    scan(
        args.directory,
        args.glob,
        args.out,
        target_size=tuple(args.target_size) if args.target_size else None,
        unlabelled=args.unlabelled or args.checkpoint is not None,
        derive=rule,
        recipe=recipe,
        note=note,
        frame_rate=args.frame_rate,
    )


EACH_VIDEO = r"(?P<group>.+)"
"""The ``[derive]`` pattern of a list to predict with: each video its own group."""


def checkpoint_recipe(path: Path) -> tuple[dict, tuple[int, int] | None]:
    """A checkpoint's ``[preprocess]`` and the crop size it trained on."""
    from .config import PreprocessParams
    from .predict import crop_size, read_checkpoint

    if not Path(path).is_file():
        raise SystemExit(f"no checkpoint {path}")
    state = read_checkpoint(path)
    trained = state.get("feature_config") or {}
    if "target_size" not in trained:
        raise SystemExit(f"{path} does not record its [preprocess]")
    recipe = {k: v for k, v in trained.items() if k in PreprocessParams.model_fields}
    return recipe, crop_size(state)

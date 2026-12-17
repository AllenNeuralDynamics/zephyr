"""Grayscale frame decoding through an ffmpeg pipe.

Piping raw grayscale out of one ffmpeg process decodes far faster at reduced resolution
than ``cv2.VideoCapture``, because scaling and colour conversion happen inside ffmpeg.
:func:`iter_frames` decodes from the file start so frame ``i`` is row ``i`` of the
timestamp table; ``start_s`` seeks, which suits grabbing a representative frame but not
exact indexing (the first frame may sit up to one GOP early), except at a keyframe
(:func:`keyframes`), where a video can be decoded in pieces side by side.
"""

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

Box = tuple[int, int, int, int]
"""Crop box in full-resolution pixels, as ``(x, y, width, height)``."""


def probe_size(video: Path) -> tuple[int, int]:
    """Return the ``(width, height)`` of a video's first stream."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def probe_duration(video: Path) -> float:
    """Seconds a video's container says it lasts (a quick look, not a count)."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return float(out.strip())


def _rate(text: str) -> float | None:
    """``"60000/1001"`` (or ``"30"``) as frames per second; ``None`` for ``0/0``, a
    missing value or anything not a positive finite number."""
    try:
        num, _, den = text.strip().partition("/")
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if 0 < value < float("inf") else None


def probe_frame_rate(video: Path) -> float | None:
    """The frame rate *video*'s first stream says it has (``avg_frame_rate``, else
    ``r_frame_rate``), or ``None`` when it says none. Metadata only: what the app
    offers the user to check, never a rate any command uses unconfirmed."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    streams = json.loads(out).get("streams") or [{}]
    stream = streams[0]
    for key in ("avg_frame_rate", "r_frame_rate"):
        rate = _rate(str(stream.get(key, "")))
        if rate is not None:
            return rate
    return None


def count_frames(video: Path) -> int:
    """Frames in *video*'s first stream, counted by demuxing (no decode)."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return int(out.strip().strip(","))


def keyframes(video: Path) -> tuple[int, np.ndarray, np.ndarray] | None:
    """*video*'s frame count, and the frame index and seek time (seconds from its
    start, half a frame early) of each keyframe, from one read of its packets (no
    decode); ``None`` when a packet has no time, so it cannot be cut at them."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,flags:format=start_time",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.split()
    start, rows = out[-1], [line.split(",") for line in out[:-1]]
    if start == "N/A" or any(r[0] == "N/A" for r in rows):
        return None
    pts = np.array([float(r[0]) for r in rows])
    order = np.sort(pts)  # packets come in decode order, frames in presentation
    key = np.array(["K" in r[1] for r in rows])
    index = np.searchsorted(order, pts[key])
    half = float(np.median(np.diff(order))) / 2 if len(order) > 1 else 0.0
    return len(order), index, order[index] - float(start) - half


def _build_command(
    video: Path,
    *,
    scale_to: tuple[int, int],
    crop: Box | None,
    start_s: float | None,
    dur_s: float | None,
    frames: int | None = None,
) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.6f}"]
    cmd += ["-i", str(video)]
    if dur_s is not None:
        cmd += ["-t", f"{dur_s:.6f}"]
    if frames is not None:
        cmd += ["-frames:v", str(frames)]

    # Emit exactly the frames that are in the file, in presentation order.
    # ffmpeg's default for a non-streamcopy output is constant frame rate, which
    # *duplicates or drops* frames to force a uniform cadence -- and a camera
    # whose timestamps are close to but not exactly uniform will silently gain
    # or lose frames under that default, shifting every later frame off its
    # timestamp.
    cmd += ["-fps_mode", "passthrough"]

    # Scale first, then crop: crop boxes are expressed in the *downsampled* frame,
    # which is the frame the annotator actually placed them on.  `area` averages
    # over the source footprint; the default bilinear kernel samples too sparsely
    # when downscaling and aliases away exactly the kind of small-amplitude
    # texture motion this pipeline is trying to measure.
    filters = [f"scale={scale_to[0]}:{scale_to[1]}:flags=area"]
    if crop is not None:
        x, y, w, h = crop
        filters.append(f"crop={w}:{h}:{x}:{y}")
    filters.append("format=gray")

    return [*cmd, "-vf", ",".join(filters), "-f", "rawvideo", "-"]


def iter_frames(
    video: Path,
    *,
    scale_to: tuple[int, int],
    crop: Box | None = None,
    start_s: float | None = None,
    dur_s: float | None = None,
    chunk_frames: int = 256,
    frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield uint8 blocks of at most *chunk_frames* frames (*frames* of them in all,
    if given).

    The frame is first scaled to *scale_to*, then optionally cropped, so *crop*
    is in ``scale_to`` coordinates and the yielded shape is the crop's height and
    width (or ``scale_to`` reversed when there is no crop).  There is no second
    rescale after the crop: what you crop is what you get.

    Blocks are views into a buffer that is not reused, so they stay valid after
    the next iteration, but they are read-only — copy before mutating.
    """
    out_w, out_h = (crop[2], crop[3]) if crop is not None else scale_to
    cmd = _build_command(
        video, scale_to=scale_to, crop=crop, start_s=start_s, dur_s=dur_s, frames=frames
    )
    frame_bytes = out_w * out_h

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes * chunk_frames)
            if not buf:
                break
            n = len(buf) // frame_bytes
            if n == 0:
                break
            yield np.frombuffer(buf, dtype=np.uint8, count=n * frame_bytes).reshape(
                n, out_h, out_w
            )
        proc.stdout.close()
        stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {video.name}: {stderr.strip()}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def decode_window(
    video: Path,
    *,
    scale_to: tuple[int, int],
    crop: Box | None = None,
    start_s: float | None = None,
    dur_s: float | None = None,
) -> np.ndarray:
    """Decode a window fully into one uint8 array; see :func:`iter_frames`."""
    blocks = list(
        iter_frames(video, scale_to=scale_to, crop=crop, start_s=start_s, dur_s=dur_s)
    )
    if not blocks:
        raise ValueError(f"No frames decoded from {video}")
    return np.concatenate(blocks, axis=0)


def clamp_box(box: Box, frame_w: int, frame_h: int) -> Box:
    """Shift *box* so it lies inside a ``frame_w`` × ``frame_h`` frame.

    The box is translated rather than resized, so the output keeps the requested
    width and height (shrinking only if the box is larger than the frame). This
    keeps every clip's crop the same shape, which the model requires.
    """
    x, y, w, h = box
    w, h = min(w, frame_w), min(h, frame_h)
    x = int(np.clip(x, 0, frame_w - w))
    y = int(np.clip(y, 0, frame_h - h))
    return x, y, w, h

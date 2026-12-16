"""Where a fragmented MP4's pieces are, so a browser can play it over a slow link.

A fragmented MP4 (``ftyp`` and a ``moov`` with ``mvex``, then ``moof`` + ``mdat`` pairs,
as recording software often writes) has no sample index up front: a ``<video>``
element pointed at it reads every ``moof`` before it shows a frame, one ranged request
each, which through an SSH tunnel takes minutes for a long recording. :func:`fragments`
reads the boxes once on the server and lists each fragment's byte range and start time,
so the client can fetch the header and the fragments around the playhead itself and feed
them to Media Source Extensions. Only the box headers, ``moov`` and the ``moof`` boxes
are read; the video is never decoded and no frame rate is involved: times are the
fragments' own decode times in the track's timescale.
"""

import struct
from pathlib import Path

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"mvex", b"moof", b"traf"}
"""Boxes made only of boxes."""
MAX_MOOF = 1 << 24
"""A ``moof`` larger than this is not read (it is not a recording's)."""


def _boxes(data: bytes, start: int = 0, end: int | None = None):
    """``(type, payload_start, box_end)`` of the boxes in ``data[start:end]``."""
    end = len(data) if end is None else end
    at = start
    while at + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, at)
        head = 8
        if size == 1:
            if at + 16 > end:
                return
            size = struct.unpack_from(">Q", data, at + 8)[0]
            head = 16
        elif size == 0:
            size = end - at
        if size < head or at + size > end:
            return
        yield kind, at + head, at + size
        at += size


def _child(data: bytes, start: int, end: int, *path: bytes) -> tuple[int, int] | None:
    """The payload span of the first box along *path* inside ``data[start:end]``."""
    for kind in path:
        for found, payload, stop in _boxes(data, start, end):
            if found == kind:
                start, end = payload, stop
                break
        else:
            return None
    return start, end


def _video_track(moov: bytes) -> tuple[int, str] | None:
    """The timescale and the MSE codec string of the movie's one track, when it is
    a single H.264 video track (anything else: None, the browser plays it as it is)."""
    traks = [(p, e) for kind, p, e in _boxes(moov) if kind == b"trak"]
    if len(traks) != 1:
        return None
    start, end = traks[0]
    hdlr = _child(moov, start, end, b"mdia", b"hdlr")
    mdhd = _child(moov, start, end, b"mdia", b"mdhd")
    stsd = _child(moov, start, end, b"mdia", b"minf", b"stbl", b"stsd")
    if not hdlr or not mdhd or not stsd or moov[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
        return None
    version = moov[mdhd[0]]
    timescale = struct.unpack_from(">I", moov, mdhd[0] + (20 if version == 1 else 12))[
        0
    ]
    entries = list(_boxes(moov, stsd[0] + 8, stsd[1]))  # after version, flags, count
    if len(entries) != 1 or entries[0][0] not in (b"avc1", b"avc3"):
        return None
    kind, payload, stop = entries[0]
    avcc = _child(
        moov, payload + 78, stop, b"avcC"
    )  # after the VisualSampleEntry fields
    if not avcc or avcc[1] - avcc[0] < 4 or timescale <= 0:
        return None
    profile, compat, level = moov[avcc[0] + 1 : avcc[0] + 4]
    return timescale, f"{kind.decode()}.{profile:02x}{compat:02x}{level:02x}"


def _decode_time(moof: bytes) -> int | None:
    """The first ``traf``'s ``tfdt`` base media decode time."""
    tfdt = _child(moof, 0, len(moof), b"traf", b"tfdt")
    if not tfdt or tfdt[1] - tfdt[0] < 8:
        return None
    if moof[tfdt[0]] == 1:
        return (
            struct.unpack_from(">Q", moof, tfdt[0] + 4)[0]
            if tfdt[1] - tfdt[0] >= 12
            else None
        )
    return struct.unpack_from(">I", moof, tfdt[0] + 4)[0]


def fragments(path: Path) -> dict | None:
    """The fragments of *path*, or None when it is not a fragmented MP4 of one H.264
    track (the browser then reads it whole, as any video).

    ``{"mime": 'video/mp4; codecs="avc1.64002a"', "init": [0, end],
    "fragments": [[time, start, end], ...]}``: ``init`` is the byte range of everything
    before the first ``moof`` (``ftyp`` and ``moov``), each fragment a ``moof`` and the
    ``mdat`` after it, ``[start, end)`` in bytes and ``time`` its decode time in
    seconds, in file order.
    """
    out: list[list] = []
    moov = None
    init_end = None
    timescale = 1
    with open(path, "rb") as f:
        size_of_file = f.seek(0, 2)
        at = 0
        pending: tuple[int, float] | None = None  # a moof waiting for its mdat
        while at + 8 <= size_of_file:
            f.seek(at)
            head = f.read(16)
            if len(head) < 8:
                break
            size, kind = struct.unpack_from(">I4s", head)
            if size == 1 and len(head) == 16:
                size = struct.unpack_from(">Q", head, 8)[0]
            elif size == 0:
                size = size_of_file - at
            if size < 8 or at + size > size_of_file:
                return None
            if kind == b"moov":
                if moov is not None or size > MAX_MOOF:
                    return None
                f.seek(at + 8)
                moov = f.read(size - 8)
                if _child(moov, 0, len(moov), b"mvex") is None:
                    return None  # not fragmented: the moov indexes every sample
                track = _video_track(moov)
                if track is None:
                    return None
                timescale = track[0]
            elif kind == b"moof":
                if moov is None or size > MAX_MOOF:
                    return None
                if init_end is None:
                    init_end = at
                f.seek(at + 8)
                decode = _decode_time(f.read(size - 8))
                if decode is None:
                    return None
                pending = (at, decode / timescale)
            elif kind == b"mdat" and pending is not None:
                out.append([pending[1], pending[0], at + size])
                pending = None
            at += size
    if moov is None or init_end is None or not out:
        return None
    return {
        "mime": f'video/mp4; codecs="{_video_track(moov)[1]}"',
        "init": [0, init_end],
        "fragments": out,
    }

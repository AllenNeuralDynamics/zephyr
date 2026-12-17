"""The server's folders as the browser sees them: one folder's listing at a time.

Every path from the client goes through :func:`checked_path`: absolute, no ``..``.
Hidden entries are left out; folders come first, in natural order.
"""

import os
import stat
import string
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath

from ..clips import natural_key
from .state import ApiError, posix

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
CHECKPOINT_SUFFIXES = (".pt",)


def checked_path(value: str, what: str = "path") -> Path:
    """*value* as a server path, or a ``400`` when it is relative or holds ``..``."""
    parts = {*PurePosixPath(value).parts, *PureWindowsPath(value).parts}
    if not value or ".." in parts:
        raise ApiError(400, f"{what} {value!r} must not contain '..'")
    path = Path(value)
    if not path.is_absolute():
        raise ApiError(400, f"{what} {value!r} must be an absolute path")
    return path


def kind(path: Path, is_dir: bool) -> str:
    if is_dir:
        return "dir"
    suffix = path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in CHECKPOINT_SUFFIXES:
        return "checkpoint"
    return "file"


def _hidden(path: Path, info) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    return path.name.startswith(".") or bool(
        attributes & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0)
    )


def roots() -> list[str]:
    """Where the server's folders start: each drive on Windows (``C:/``), else ``/``."""
    if os.name != "nt":
        return ["/"]
    if hasattr(os, "listdrives"):  # Python 3.12
        drives = os.listdrives()
    else:
        import ctypes

        mask = ctypes.windll.kernel32.GetLogicalDrives()
        drives = [
            f"{c}:\\" for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1
        ]
    return [Path(d).as_posix() for d in drives]


def frame_rate(video: Path) -> float | None:
    """The frame rate *video*'s metadata states (:func:`zephyr.video.probe_frame_rate`),
    ``None`` when it states none or cannot be read: a value the app shows the user to
    check before anything uses it, never one it uses itself."""
    if not video.is_file():
        raise ApiError(404, f"no video file {posix(video)}")
    from ..video import probe_frame_rate

    try:
        return probe_frame_rate(video)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def listing(folder: Path | None) -> dict:
    """The contract's ``Listing`` of *folder* (default: the user's home), with the
    server's ``roots`` so a browser can reach another drive."""
    folder = (Path.home() if folder is None else folder).resolve()
    if not folder.is_dir():
        raise ApiError(404, f"{posix(folder)} is not a folder")
    try:
        children = list(folder.iterdir())
    except OSError as exc:
        raise ApiError(403, f"cannot read {posix(folder)}: {exc.strerror}") from exc
    entries = []
    for child in children:
        try:
            info = child.stat()
        except OSError:
            continue
        if _hidden(child, info):
            continue
        is_dir = stat.S_ISDIR(info.st_mode)
        entries.append(
            {
                "name": child.name,
                "path": child.as_posix(),
                "kind": kind(child, is_dir),
                "size": None if is_dir else info.st_size,
            }
        )
    entries.sort(
        key=lambda e: (e["kind"] != "dir", natural_key(Path(e["name"].lower())))
    )
    parent = folder.parent
    return {
        "path": folder.as_posix(),
        "parent": None if parent == folder else parent.as_posix(),
        "entries": entries,
        "roots": roots(),
    }

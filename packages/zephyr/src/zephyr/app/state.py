"""What one server holds: the open project, the session token, the recent projects,
the :class:`~.jobs.JobManager` and the :class:`~.log.ActivityLog`.

Recent projects live in the user's config folder (:func:`config_path`), never in a
project. :class:`ApiError` is how a route answers a 4xx with a ``reason``.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import ClipList, load
from ..gui.project import Project, run_label
from .jobs import JobManager
from .log import ActivityLog

VIDEO_LIST = "videos.toml"
"""A Measure set's clip list in its ``predictions/<name>/`` folder (as
``gui.predicting.VIDEO_LIST``, which imports Qt)."""
PREDICTION_SUFFIX = ".prediction.parquet"
"""A video's predictions beside its set's list (``zephyr.predict.SUFFIX``, which
imports torch)."""
RECENT = 10
"""Recent projects remembered."""
SHOWN = 5
"""Recent projects the session lists."""


class ApiError(Exception):
    """A 4xx answer: ``{"detail": detail, "reason": reason, **extra}``."""

    def __init__(
        self, status: int, detail: str, reason: str | None = None, **extra
    ) -> None:
        super().__init__(detail)
        self.status, self.detail, self.reason, self.extra = (
            status,
            detail,
            reason,
            extra,
        )

    def body(self) -> dict:
        out = {"detail": self.detail}
        if self.reason is not None:
            out["reason"] = self.reason
        return out | self.extra


def config_path() -> Path:
    """The app's settings file: ``%APPDATA%\\zephyr\\app.json`` on Windows,
    ``$XDG_CONFIG_HOME/zephyr/app.json`` (``~/.config``) elsewhere."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming"
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "zephyr" / "app.json"


def posix(path: Path) -> str:
    """A server path as the API sends it: absolute, forward slashes."""
    return Path(path).resolve().as_posix()


def set_summaries(project: Project) -> list[dict]:
    """The project's Measure sets (``predictions/<name>/videos.toml``): videos, how
    many have a crop and how many are predicted, and the network each is for."""
    from .measure import recorded_checkpoint

    out = []
    for path in sorted(project.predictions_dir.glob(f"*/{VIDEO_LIST}")):
        try:
            clips = load(ClipList, path, check_files=False).resolve()
        except (OSError, ValueError):
            continue
        predicted = sum(
            clip.video is not None
            and (path.parent / f"{clip.video.stem}{PREDICTION_SUFFIX}").is_file()
            for clip in clips
        )
        out.append(
            {
                "name": path.parent.name,
                "videos": len(clips),
                "placed": sum(clip.box is not None for clip in clips),
                "predicted": predicted,
                "checkpoint": (
                    posix(Path(found))
                    if (found := recorded_checkpoint(path.parent))
                    else None
                ),
            }
        )
    return out


def project_info(project: Project) -> dict:
    """The contract's ``ProjectInfo``: with the Train path's clip lists (the
    ``*.toml`` at its root) and experiments."""
    from .lists import summary

    return {
        "lists": [summary(project, path) for path in project.clip_lists()],
        "experiments": [path.stem for path in project.experiments()],
        "root": posix(project.root),
        "name": project.root.name,
        "checkpoints": [
            {"path": posix(path), "label": run_label(path.parent, project.runs_dir)}
            for path in project.checkpoints()
        ],
        "sets": set_summaries(project),
    }


@dataclass
class AppState:
    """The server's state: *project* (None until one is opened) and *token*, which
    every ``/api`` call must carry."""

    project: Project | None
    token: str
    jobs: JobManager = field(default_factory=JobManager)
    recent_file: Path = field(default_factory=config_path)
    log: ActivityLog = field(default_factory=ActivityLog)

    def __post_init__(self) -> None:
        if self.jobs.activity is None:
            self.jobs.activity = self.log

    def open_project(self, path: Path, *, create: bool = False) -> Project:
        """Open *path* (made a project with *create*) and remember it."""
        made = not Project.exists(Path(path))
        self.project = Project.open(Path(path), create=create)
        self.remember(self.project.root)
        root = posix(self.project.root)
        self.log.add(
            "app", f"Made a project in {root}" if made else f"Opened the project {root}"
        )
        return self.project

    def recent(self) -> list[dict]:
        """The contract's ``Recent`` entries: at most :data:`SHOWN`, newest first,
        those whose folder is gone left out; ``opened`` is None for an entry saved
        before it was recorded."""
        return self._saved()[:SHOWN]

    def _saved(self) -> list[dict]:
        try:
            saved = json.loads(self.recent_file.read_text(encoding="utf-8"))["recent"]
        except (OSError, ValueError, KeyError, TypeError):
            return []
        return [
            {
                "path": str(r["path"]),
                "name": str(r["name"]),
                "opened": r["opened"] if isinstance(r.get("opened"), str) else None,
            }
            for r in saved
            if isinstance(r, dict) and Path(str(r.get("path"))).is_dir()
        ]

    def remember(self, root: Path) -> None:
        entry = {
            "path": posix(root),
            "name": Path(root).name,
            "opened": datetime.now(UTC).isoformat(),
        }
        recent = [entry] + [r for r in self._saved() if r["path"] != entry["path"]]
        try:
            saved = json.loads(self.recent_file.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError):
            saved = {}
        saved["recent"] = recent[:RECENT]
        try:
            self.recent_file.parent.mkdir(parents=True, exist_ok=True)
            self.recent_file.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        except OSError:
            pass  # a read-only home: the app works, it only forgets

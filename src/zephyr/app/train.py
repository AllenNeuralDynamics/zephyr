"""The Train path after labelling: the split (experiments), training and results.

An experiment is ``experiments/<name>.toml`` (:meth:`Project.new_experiment` writes
the form's; the text editor writes any, an existing one only when the user says
so); its runs are ``runs/<experiment>/[smoke/]<fold>/seed-<n>/``. Preprocessing,
training and scoring are ``zephyr`` commands run as jobs; whatever would fill the
cache, delete a run or score one again answers ``409`` with a ``reason`` until the
call is repeated with the confirming field. A run's progress is its
``history.json``, streamed while the client watches; the stream ends when the server
stops (:meth:`~.log.ActivityLog.close`).
"""

import asyncio
import json
import math
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from ..config import FOLD_NAME, Experiment, TrainParams, load
from .command import Job
from .decimate import envelope
from .files import checked_path
from .jobs import FINAL, RUNNING
from .lists import Lists, list_name
from .measure import DEVICE, _free_bytes, key_of, list_version, recording_of
from .project import (
    RUN_FILES,
    Project,
    cache_need,
    experiment_lists,
    is_smoke,
    read_history,
    run_label,
    run_status,
    split_groups,
)
from .state import ApiError, AppState, posix

RUN_LINE = re.compile(r"^=== (\S+)\s+seed (\S+)\s+-> (.+)$")
"""What ``zephyr run`` prints as each (fold, seed) starts."""
AMP = r"^(bf16|fp16|off)$"
MEASURES = (
    ("correlation", "correlation"),
    ("inhale_f1", "inhale F1"),
    ("exhale_f1", "exhale F1"),
    ("kl_ibi", "KL-IBI"),
    ("head_inhale_f1", "head inhale F1"),
)
"""The scores the results show, in their order and words."""
HISTORY_POLL = 1.0
"""Seconds between looks at a watched run's ``history.json``."""
KEEPALIVE = 15.0
MAX_TEXT = 1024 * 1024
HEAD_THRESHOLDS = tuple(round(0.2 + 0.05 * k, 2) for k in range(14))
"""The onset thresholds a form's experiment sweeps on its validation sessions (0.20 to
0.85, the grid ``docs/reference/experiments.md`` gives): training then settles
``best.pt``'s threshold and writes its quality-control reference."""


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _nums(values) -> list:
    values = np.asarray(values, float)
    return [float(v) if math.isfinite(v) else None for v in values]


def experiment_name(name: str) -> str:
    if not FOLD_NAME.match(name) or name in (".", ".."):
        raise ApiError(
            400, f"experiment name {name!r}: letters, digits, '.', '_' or '-'"
        )
    return name


def run_id(run: Path) -> str:
    """A run folder as the API names it: its path, URL-safe base64."""
    return key_of(posix(run))


# ---- request bodies -------------------------------------------------------------------


class SplitBody(BaseModel):
    list: str
    shares: tuple[float, float, float] = (60, 20, 20)
    draw: int = Field(default=1, ge=0)


class NewExperiment(BaseModel):
    name: str
    list: str
    train: list[str] = Field(min_length=1)
    val: list[str] = []
    test: dict[str, list[str]] | list[str]
    seeds: list[int] = [1]
    epochs: int | None = Field(default=None, ge=1, le=10000)
    steps_per_epoch: int | None = Field(default=None, ge=1, le=100000)
    device: str | None = Field(default=None, pattern=r"^(cpu|mps|cuda(:\d{1,2})?)$")
    amp: str | None = Field(default=None, pattern=AMP)
    num_workers: int | None = Field(default=None, ge=0, le=64)
    confirm_no_validation: bool = False
    """Write it without validation sessions: no calibration, no quality-control
    reference."""


class ExperimentText(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    version: str | None = None
    """The version read; None for a new file."""
    overwrite: bool = False
    """Save even though the file changed on disk since it was read."""
    replace: bool = False
    """The user agrees to replace an existing experiment."""


class Preprocess(BaseModel):
    experiment: str | None = None
    list: str | None = None
    confirm_cache: bool = False


class Snippets(BaseModel):
    clips: int = Field(default=4, ge=1, le=12)
    seconds: int = Field(default=20, ge=2, le=120)


class RunBody(BaseModel):
    experiment: str
    mode: str = Field(pattern=r"^(smoke|run|resume)$")
    snippets: Snippets | None = Snippets()
    device: str | None = Field(default=None, pattern=DEVICE)
    amp: str | None = Field(default=None, pattern=AMP)
    restart: bool = False
    """The user agrees to delete the runs there (smoke and run)."""
    rescore: bool = False
    """The user agrees to score finished runs again (resume)."""
    confirm_cache: bool = False


class EvaluateBody(BaseModel):
    list: str | None = None
    """Score on this clip list of the project (``zephyr evaluate``); None: on the
    run's own test groups (``zephyr run --evaluate-only``)."""
    rescore: bool = False
    confirm_cache: bool = False
    device: str | None = Field(default=None, pattern=DEVICE)


# ---- the state of training ------------------------------------------------------------


class Training:
    """The runs this server started (to say which one trains now)."""

    def __init__(self, state: AppState) -> None:
        self.app = state
        self.started: dict[str, list[Path]] = {}
        """Job id: the run folders it trains or scores."""

    @property
    def project(self) -> Project:
        if self.app.project is None:
            raise ApiError(400, "open a project first", "no_project")
        return self.app.project

    def experiment_path(self, name: str, *, exists: bool = True) -> Path:
        path = self.project.experiments_dir / f"{experiment_name(name)}.toml"
        if exists and not path.is_file():
            raise ApiError(404, f"no experiment experiments/{name}.toml")
        return path

    def loaded(self, path: Path) -> Experiment:
        try:
            return load(Experiment, path)
        except (ValueError, OSError) as exc:
            raise ApiError(
                400, f"{path.name} does not load: {exc}", "invalid_experiment"
            ) from None

    def run_path(self, id: str) -> Path:
        """The run folder *id* names: one with a run's files, or one a job of this
        server is about to train (followed before its first file is written)."""
        path = checked_path(recording_of(id), "run")
        if path.is_dir() and any((path / n).is_file() for n in RUN_FILES):
            return path.resolve()
        if path.resolve() in self.busy():
            return path.resolve()
        raise ApiError(404, f"no run in {path.as_posix()}")

    def busy(self) -> dict[Path, bool]:
        """The run folders of jobs queued or running: True for the one training or
        scoring now (the last ``=== fold seed`` line its job printed)."""
        out: dict[Path, bool] = {}
        for id, runs in self.started.items():
            record = self.app.jobs.get(id)
            if record is None or record.state in FINAL:
                continue
            current = None
            if record.state == RUNNING:
                for line in reversed(record.lines):
                    if match := RUN_LINE.match(line.strip()):
                        current = Path(match.group(3)).resolve()
                        break
            for run in runs:
                out[run] = out.get(run, False) or run == current
        return out

    def owners(self) -> dict[Path, tuple[str, str, int, bool]]:
        """Each run folder the project's experiments name: experiment, fold, seed,
        smoke."""
        out = {}
        for path in self.project.experiments():
            for smoke in (False, True):
                try:
                    experiment = load(Experiment, path)
                except (ValueError, OSError):
                    break
                root = (
                    experiment.output_dir / "smoke" if smoke else experiment.output_dir
                )
                for fold in experiment.fold:
                    for seed in experiment.seeds:
                        run = root.resolve() / fold.name / f"seed-{seed}"
                        out[run] = (path.stem, fold.name, seed, smoke)
        return out

    def summary(self, run: Path, owners=None, busy=None) -> dict:
        """The contract's ``RunSummary``."""
        project = self.project
        owners = self.owners() if owners is None else owners
        busy = self.busy() if busy is None else busy
        rows = read_history(run)
        try:
            config = json.loads((run / "config.json").read_text())
            planned = int(config["fold"]["train_params"]["epochs"])
        except (OSError, ValueError, KeyError, TypeError):
            planned = None
        best = [r["epoch"] + 1 for r in rows if r.get("since_best") == 0]
        seconds = [r["seconds"] for r in rows if _num(r.get("seconds")) is not None]
        owner = owners.get(run)
        inside = run.is_relative_to(project.runs_dir.resolve())
        scored = (run / "evaluation.json").is_file()
        scores = (["test"] if scored else []) + sorted(
            p.stem for p in (run / "scores").glob("*.json")
        )
        return {
            "id": run_id(run),
            "label": run_label(run, project.runs_dir),
            "path": posix(run),
            "experiment": None if owner is None else owner[0],
            "fold": None if owner is None else owner[1],
            "seed": None if owner is None else owner[2],
            "smoke": is_smoke(run, project.runs_dir),
            "inside": inside,
            "status": run_status(run),
            "epochs": len(rows),
            "planned": planned,
            "best_epoch": best[-1] if best else None,
            "seconds_per_epoch": round(sum(seconds) / len(seconds), 1)
            if seconds
            else None,
            "trained": (run / "best.pt").is_file(),
            "finished": scored,
            "stopped": (run / "last.pt").is_file() and not scored and run not in busy,
            "queued": run in busy and not busy[run],
            "running": busy.get(run, False),
            "checkpoint": posix(run / "best.pt")
            if (run / "best.pt").is_file()
            else None,
            "scores": scores,
            "modified": datetime.fromtimestamp(run.stat().st_mtime, UTC).isoformat()
            if run.exists()
            else None,
        }

    def cache_ask(self, lists: list[Path], cache: Path) -> None:
        """``409 cache_space`` when preprocessing *lists* into *cache* would add
        anything (nothing to ask when it is all cached, or the lists do not load:
        the command says what is wrong)."""
        try:
            need = cache_need(lists, cache)
        except (ValueError, OSError):
            return
        if need.todo:
            raise ApiError(
                409,
                f"preprocessing writes about {need.bytes} bytes into {cache.name}/ for "
                f"{need.todo} clip(s)",
                "cache_space",
                need_bytes=need.bytes,
                free_bytes=_free_bytes(cache),
                todo=need.todo,
                cached=need.cached,
                unknown=need.unknown,
            )


def experiment_summary(training: Training, path: Path, owners=None) -> dict:
    """The contract's ``ExperimentSummary``."""
    project = training.project
    out = {
        "name": path.stem,
        "path": posix(path),
        "error": None,
        "folds": [],
        "seeds": [],
        "lists": [],
        "output_dir": None,
        "inside": True,
        "runs": {"real": 0, "smoke": 0, "trained": 0, "scored": 0},
        "machine": None,
    }
    try:
        experiment = load(Experiment, path)
    except (ValueError, OSError) as exc:
        out["error"] = str(exc)
        return out
    out["folds"] = [
        {
            "name": fold.name,
            "train": [g for s in fold.train for g in (s.groups or ["all"])],
            "val": None if fold.val is None else list(fold.val.groups or ["all"]),
            "val_fraction": None
            if fold.val is not None
            else fold.train_params.val_fraction,
            "test": {n: list(s.groups or ["all"]) for n, s in fold.test.items()},
            "epochs": fold.train_params.epochs,
            "steps_per_epoch": fold.train_params.steps_per_epoch,
        }
        for fold in experiment.fold
    ]
    out["seeds"] = list(experiment.seeds)
    out["lists"] = [posix(p) for p in experiment_lists(experiment)]
    out["output_dir"] = posix(experiment.output_dir)
    out["inside"] = not project.runs_outside(path)
    real = [r for r in project.run_dirs(path) if run_status(r)]
    smoke = [r for r in project.run_dirs(path, smoke=True) if run_status(r)]
    out["runs"] = {
        "real": len(real),
        "smoke": len(smoke),
        "trained": sum((r / "best.pt").is_file() for r in real),
        "scored": sum((r / "evaluation.json").is_file() for r in real),
    }
    out["machine"] = {
        "device": experiment.device,
        "amp": experiment.amp,
        "num_workers": experiment.num_workers,
    }
    return out


def _runs_ask(project: Project, started: list[tuple[Path, str]], smoke: bool) -> None:
    raise ApiError(
        409,
        f"{len(started)} {'smoke ' if smoke else ''}run(s) exist; running again "
        "deletes them (checkpoints, history and scores) and trains from scratch",
        "runs_exist",
        smoke=smoke,
        runs=[
            {"label": run_label(run, project.runs_dir), "status": status}
            for run, status in started
        ],
    )


def train_router(state: AppState, lists: Lists) -> APIRouter:
    """The ``/train`` routes of experiments, training and results."""
    router = APIRouter(prefix="/train")
    training = Training(state)

    # ---- split -----------------------------------------------------------------------

    @router.post("/split")
    def split(body: SplitBody) -> dict:
        """Draw the list's sessions into train, validation and test in *shares*
        (the form's Auto split); nothing is written."""
        path = lists.path(body.list)
        groups = list(dict.fromkeys(c.group for c in lists.load(path).resolve()))
        try:
            train, val, test = split_groups(groups, body.shares, body.draw)
        except ValueError as exc:
            raise ApiError(400, f"cannot split: {exc}") from None
        return {"train": train, "val": val, "test": test, "name": f"split-{body.draw}"}

    @router.get("/experiments")
    def experiments() -> list[dict]:
        return [experiment_summary(training, p) for p in training.project.experiments()]

    @router.post("/experiments")
    def new_experiment(body: NewExperiment) -> dict:
        """Write ``experiments/<name>.toml`` from the form: validated first, never over an existing one."""
        project = training.project
        source = lists.path(body.list)
        path = training.experiment_path(body.name, exists=False)
        if path.exists():
            raise ApiError(
                409,
                f"experiments/{path.name} exists: give the new one another name (or "
                "edit that one as text)",
                "experiment_exists",
            )
        if not body.val and not body.confirm_no_validation:
            raise ApiError(
                409,
                "no session is set aside for stopping early: no calibration will be "
                "made (no quality-control reference; the onset threshold stays 0.5)",
                "no_validation",
            )
        test = body.test if isinstance(body.test, dict) else {"test": body.test}
        params = {}
        defaults = TrainParams()
        if body.epochs is not None and body.epochs != defaults.epochs:
            params["epochs"] = body.epochs
        if (
            body.steps_per_epoch is not None
            and body.steps_per_epoch != defaults.steps_per_epoch
        ):
            params["steps_per_epoch"] = body.steps_per_epoch
        if body.val and TrainParams(**params).w_onset > 0:
            # The app's experiments are zephyr networks with an onset head: calibrate
            # them on the validation sessions (TrainParams' own default stays empty).
            params["head_thresholds"] = list(HEAD_THRESHOLDS)
        try:
            written = project.new_experiment(
                body.name,
                train=body.train,
                val=body.val or None,
                test=test,
                seeds=tuple(body.seeds) or (1,),
                train_params=params,
                machine={
                    "device": body.device,
                    "amp": body.amp,
                    "num_workers": body.num_workers,
                },
                clip_list=source,
            )
        except ValueError as exc:
            raise ApiError(400, str(exc), "invalid_experiment") from None
        state.log.add(
            "app",
            f"Wrote experiments/{written.name}: train {', '.join(body.train)}; "
            f"test {', '.join(g for gs in test.values() for g in gs)}",
        )
        return experiment_summary(training, written)

    @router.get("/experiments/{name}/cache")
    def experiment_cache(name: str) -> dict:
        """What preprocessing the experiment's lists would add to its cache (the
        numbers ``409 cache_space`` carries), to show before anything is asked;
        nothing is written. A list that does not load counts nothing."""
        experiment = training.loaded(training.experiment_path(name))
        cache = experiment.features_dir
        try:
            need = cache_need(experiment_lists(experiment), cache)
        except (ValueError, OSError):
            need = None
        return {
            "need_bytes": 0 if need is None else need.bytes,
            "free_bytes": _free_bytes(cache),
            "todo": 0 if need is None else need.todo,
            "cached": 0 if need is None else need.cached,
            "unknown": 0 if need is None else need.unknown,
        }

    @router.get("/experiments/{name}/text")
    def read_experiment(name: str) -> dict:
        path = training.experiment_path(name)
        data = path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ApiError(400, f"experiments/{path.name} is not UTF-8") from None
        return {"text": text, "version": list_version(data)}

    @router.put("/experiments/{name}/text")
    def save_experiment(name: str, body: ExperimentText) -> dict:
        """Save an experiment from text: loaded first (refused with the loader's
        message when it does not), never over a change made on disk since it was
        read unless *overwrite*, and an existing experiment only with *replace*
        (the user overrides the file themselves)."""
        project = training.project
        path = training.experiment_path(name, exists=False)
        shown = f"experiments/{path.name}"
        data = body.text.encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        try:
            try:
                tomllib.loads(body.text)
                load(Experiment, part)
            except (ValueError, OSError, ValidationError) as exc:
                why = str(exc).replace(str(part.resolve()), shown)
                raise ApiError(
                    400, f"{shown} is not saved: {why}", "invalid_experiment"
                ) from None
            exists = path.is_file()
            if exists:
                current = list_version(path.read_bytes())
                if (
                    body.version is not None
                    and current != body.version
                    and not body.overwrite
                ):
                    raise ApiError(
                        409,
                        f"{shown} changed on disk since it was read",
                        "experiment_changed",
                        version=current,
                    )
                if not body.replace:
                    real = [r for r in project.run_dirs(path) if run_status(r)]
                    raise ApiError(
                        409,
                        f"{shown} exists; saving replaces it"
                        + (
                            f" ({len(real)} run(s) were trained from it; they keep "
                            "their own config.json)"
                            if real
                            else ""
                        ),
                        "experiment_exists",
                        runs=len(real),
                    )
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        state.log.add(
            "app",
            f"{'Replaced' if exists else 'Wrote'} {shown} from the editor"
            + (" (over a change on disk)" if body.overwrite else ""),
        )
        return {"text": body.text, "version": list_version(data)} | {
            "experiment": experiment_summary(training, path)
        }

    # ---- preprocess and train --------------------------------------------------------

    def lists_and_cache(body_experiment: str | None, body_list: str | None):
        if (body_experiment is None) == (body_list is None):
            raise ApiError(400, "give experiment or list")
        if body_experiment is not None:
            path = training.experiment_path(body_experiment)
            experiment = training.loaded(path)
            return experiment_lists(experiment), experiment.features_dir, path.stem
        path = lists.path(body_list)
        return [path], training.project.cache_dir, path.stem

    def preprocess_job(chosen: list[Path], cache: Path) -> Job:
        argv = [*map(str, chosen), "--cache", str(cache)]
        return Job("preprocess", argv, training.project.root)

    @router.post("/preprocess")
    def preprocess(body: Preprocess) -> dict:
        """Crop every clip of the experiment's lists (or one list) into the cache
        once; asks first how much it writes."""
        chosen, cache, what = lists_and_cache(body.experiment, body.list)
        if not body.confirm_cache:
            training.cache_ask(chosen, cache)
        record = state.jobs.submit(
            [preprocess_job(chosen, cache)], f"Preprocessing the clips of {what}"
        )
        return {"job": record.to_json()}

    @router.post("/runs")
    def start(body: RunBody) -> dict:
        """Smoke run (two steps, from scratch, under ``smoke/``), run (from scratch:
        ``--restart``) or resume a stopped run, each asked first when it deletes or
        scores runs again, or fills the cache."""
        project = training.project
        path = training.experiment_path(body.experiment)
        experiment = training.loaded(path)
        outside = project.runs_outside(path)
        if outside:
            raise ApiError(
                400,
                f"{path.name} trains into {outside[0].parent.parent.as_posix()}, "
                "outside this project's runs/: the app never writes there",
                "runs_outside",
            )
        smoke = body.mode == "smoke"
        if body.mode in ("smoke", "run") and not body.restart:
            started = project.started_runs(path, smoke=smoke)
            if started:
                _runs_ask(project, started, smoke)
        if body.mode == "resume" and not body.rescore:
            scored = project.scored_runs(path)
            if scored:
                raise ApiError(
                    409,
                    f"resume also scores {len(scored)} finished run(s) again, "
                    "replacing their evaluation.json",
                    "rescore",
                    runs=[run_label(r, project.runs_dir) for r in scored],
                )
        chosen, cache = experiment_lists(experiment), experiment.features_dir
        if not body.confirm_cache:
            training.cache_ask(chosen, cache)
        argv = [str(path), "--save-traces"]  # for Results to draw
        if smoke:
            argv += ["--smoke", "--restart"]
        elif body.mode == "run":
            argv.append("--restart")
        else:
            argv.append("--resume")
        if body.device is not None:
            argv += ["--device", body.device]
        if body.amp is not None:
            argv += ["--amp", body.amp]
        snippets = None if body.snippets is None else body.snippets.model_dump()
        jobs = []
        try:
            need = cache_need(chosen, cache).todo
        except (ValueError, OSError):
            need = 0
        if need:
            jobs.append(preprocess_job(chosen, cache))
        jobs.append(Job("run", argv, project.root, snippets=snippets))
        label = {
            "smoke": f"Smoke run of {path.stem}",
            "run": f"Training {path.stem}",
            "resume": f"Resuming {path.stem}",
        }[body.mode]
        asked = [
            word
            for word, given in (
                ("deleting the runs there", body.restart),
                ("scoring finished runs again", body.rescore),
                ("the cache space", body.confirm_cache and need),
            )
            if given
        ]
        state.log.add(
            "app",
            f"Asked for: {label}"
            + (f" on {body.device}" if body.device else "")
            + (f"; confirmed {' and '.join(asked)}" if asked else ""),
        )
        record = state.jobs.submit(jobs, label)
        runs = [r.resolve() for r in project.run_dirs(path, smoke=smoke)]
        training.started[record.id] = runs
        return {"job": record.to_json(), "runs": [run_id(r) for r in runs]}

    # ---- runs and results ------------------------------------------------------------

    @router.get("/runs")
    def runs(experiment: str | None = None) -> list[dict]:
        """The project's runs: real ones first, newest first; smoke runs after."""
        project = training.project
        owners, busy = training.owners(), training.busy()
        found = [r.resolve() for r in project.runs()]
        for run_list in training.started.values():  # queued: no file yet
            found += [r for r in run_list if r in busy and r not in found]
        found.sort(key=lambda r: is_smoke(r, project.runs_dir))
        out = [
            training.summary(r, owners, busy)
            for r in dict.fromkeys(found)
            if r.exists() or r in busy
        ]
        if experiment is not None:
            out = [r for r in out if r["experiment"] == experiment]
        return out

    @router.get("/runs/{id}")
    def run(id: str) -> dict:
        return training.summary(training.run_path(id))

    @router.get("/runs/{id}/history")
    def history(id: str, after: int = Query(0, ge=0)) -> dict:
        """The run's ``history.json`` rows from epoch *after* on."""
        run = training.run_path(id)
        rows = read_history(run)
        return {"rows": [_row(r) for r in rows[after:]], "next": len(rows)}

    @router.get("/runs/{id}/events")
    def events(id: str, after: int = Query(0, ge=0)):
        """``text/event-stream`` of the run while it is watched: ``history`` with
        the rows added since (first those from *after*), ``status`` with the
        ``RunSummary`` when it changes. It never ends by itself: the client closes
        it, or the server stopping ends it."""
        run = training.run_path(id)

        async def stream():
            queue, _ = state.log.subscribe(None)
            sent, last = after, None
            try:
                while True:
                    rows = await asyncio.to_thread(read_history, run)
                    if len(rows) > sent:
                        payload = {
                            "rows": [_row(r) for r in rows[sent:]],
                            "next": len(rows),
                        }
                        sent = len(rows)
                        yield f"event: history\ndata: {json.dumps(payload)}\n\n"
                    summary = await asyncio.to_thread(training.summary, run)
                    summary.pop("modified", None)
                    if summary != last:
                        last = summary
                        yield f"event: status\ndata: {json.dumps(summary)}\n\n"
                    loop = asyncio.get_running_loop()
                    deadline = loop.time() + HISTORY_POLL
                    while (left := deadline - loop.time()) > 0:
                        try:  # the log's queue ends the stream when the server stops
                            item = await asyncio.wait_for(queue.get(), left)
                        except TimeoutError:
                            break
                        if item is None:
                            return
            finally:
                state.log.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/runs/{id}/scores/{source}")
    def scores(id: str, source: str) -> dict:
        """A run's scores: ``test`` (``evaluation.json``) or a clip list it was
        scored on (``scores/<list>.json``), per group and per clip."""
        run = training.run_path(id)
        if source == "test":
            path = run / "evaluation.json"
        else:
            path = run / "scores" / f"{list_name(source)}.json"
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            raise ApiError(404, f"no scores {source!r} for this run") from None
        recorded = result.get("head_threshold")
        threshold = recorded.get("value") if isinstance(recorded, dict) else None
        names = [n for n, _ in MEASURES]
        return {
            "source": source,
            "file": posix(path),
            "head_threshold": _num(threshold),
            "measures": [{"name": n, "label": label} for n, label in MEASURES],
            "groups": [
                {
                    "name": group,
                    "recordings": len(found.get("recordings", [])),
                    "summary": {
                        n: _num(found.get("summary", {}).get(n)) for n in names
                    },
                }
                for group, found in result.get("groups", {}).items()
            ],
            "clips": [
                {
                    "group": row.get("group"),
                    "clip_id": row.get("clip_id"),
                    "values": {n: _num(row.get(n)) for n in names},
                }
                for row in result.get("clips", [])
            ],
            "summary": {n: _num(result.get("summary", {}).get(n)) for n in names},
        }

    @router.get("/runs/{id}/trace")
    def scored_trace(
        id: str,
        clip: str,
        px: int = Query(1200, ge=1, le=20000),
        t0: float | None = Query(None, allow_inf_nan=False),
        t1: float | None = Query(None, allow_inf_nan=False),
    ) -> dict:
        """A test clip's saved trace against its sensor (``traces/``), with both
        inhales; ``404`` without a saved trace (or one of no samples)."""
        run = training.run_path(id)
        try:
            found = training.project.scored_trace(run, clip)
        except (OSError, ValueError) as exc:
            raise ApiError(400, f"{clip} cannot be read: {exc}") from None
        if found is None:
            raise ApiError(
                404, f"no trace saved for {clip}: score the run's test groups again"
            )
        time_ = np.asarray(found["time"], float)
        if not len(time_):
            raise ApiError(404, f"the trace saved for {clip} has no samples")
        origin = float(time_[0])
        t = time_ - origin
        a = 0.0 if t0 is None else t0
        b = float(t[-1]) if t1 is None else t1
        out = {"clip": clip, "origin": origin, "duration": float(t[-1])}
        c, lo, hi = envelope(t, found["signal"], a, b, px)
        out["prediction"] = {"t": _nums(c), "lo": _nums(lo), "hi": _nums(hi)}
        out["truth"] = None
        if found["truth"] is not None:
            c, lo, hi = envelope(t, found["truth"], a, b, px)
            out["truth"] = {"t": _nums(c), "lo": _nums(lo), "hi": _nums(hi)}
        out["onset"] = None
        if found["onset"] is not None:
            c, _, hi = envelope(t, found["onset"], a, b, px)
            out["onset"] = {"t": _nums(c), "hi": _nums(hi)}
        out["threshold"] = _num(found["threshold"])
        out["inhale"] = _nums(np.asarray(found["inhale"], float) - origin)
        truth_inhale = found["truth_inhale"]
        out["truth_inhale"] = (
            None
            if truth_inhale is None
            else _nums(np.asarray(truth_inhale, float) - origin)
        )
        return out

    @router.post("/runs/{id}/evaluate")
    def evaluate(id: str, body: EvaluateBody) -> dict:
        """Score the run's ``best.pt`` on its own test groups, or on another clip
        list of the project (into ``scores/<list>.json``); asked first when it
        replaces scores, or fills the cache."""
        project = training.project
        run = training.run_path(id)
        if not run.is_relative_to(project.runs_dir.resolve()):
            raise ApiError(
                400,
                "a run folder from elsewhere is read, never written to",
                "runs_outside",
            )
        if not (run / "best.pt").is_file():
            raise ApiError(400, f"{run.name} has no best.pt yet", "no_checkpoint")
        if body.list is None:
            owner = training.owners().get(run)
            if owner is None:
                raise ApiError(
                    400,
                    "only runs of this project's experiments are scored on their test "
                    "groups",
                    "not_an_experiment_run",
                )
            out = run / "evaluation.json"
            experiment = training.loaded(training.experiment_path(owner[0]))
            chosen, cache = experiment_lists(experiment), experiment.features_dir
        else:
            source = lists.path(body.list)
            out = run / "scores" / f"{source.stem}.json"
            chosen, cache = [source], project.cache_dir
        if out.is_file() and not body.rescore:
            raise ApiError(
                409,
                f"{run_label(run, project.runs_dir)} has {out.name} already; scoring "
                "again replaces it",
                "rescore",
                file=posix(out),
            )
        if not body.confirm_cache:
            training.cache_ask(chosen, cache)
        jobs = []
        try:
            need = cache_need(chosen, cache).todo
        except (ValueError, OSError):
            need = 0
        if need:
            jobs.append(preprocess_job(chosen, cache))
        if body.list is None:
            experiment_name_, fold, seed, smoke = owner
            argv = [
                str(training.experiment_path(experiment_name_)),
                "--evaluate-only",
                "--folds",
                fold,
                "--seeds",
                str(seed),
                "--save-traces",
            ] + (["--smoke"] if smoke else [])
            if body.device is not None:
                argv += ["--device", body.device]
            jobs.append(Job("run", argv, project.root))
            label = f"Scoring {run_label(run, project.runs_dir)} on its test groups"
        else:
            argv = ["--checkpoint", str(run / "best.pt"), "--clips", str(source)]
            argv += ["--cache", str(project.cache_dir), "--out", str(out)]
            if body.device is not None:
                argv += ["--device", body.device]
            jobs.append(Job("evaluate", argv, project.root))
            label = f"Scoring {run_label(run, project.runs_dir)} on {source.stem}"
        state.log.add(
            "app",
            f"Asked for: {label}"
            + ("; confirmed replacing the scores" if body.rescore else ""),
        )
        record = state.jobs.submit(jobs, label)
        training.started[record.id] = [run]
        return {"job": record.to_json()}

    return router


def _row(row: dict) -> dict:
    """A history row as JSON can carry it: numbers (NaN as null) and flags."""
    out = {}
    for key, value in row.items():
        if isinstance(value, bool) or value is None:
            out[key] = value
        elif isinstance(value, int | float):
            out[key] = _num(value)
    return out

"""The server's jobs: chains of :class:`zephyr.app.command.Job` run one after another.

A :class:`JobRecord` is one chain under one label, run in order and stopped at the
first failure; records run one at a time, oldest first. A thread polls the running
job every 200 ms, keeps its log and the validation snippets a ``run`` prints, reads
its progress line (:mod:`zephyr.progress`) and feeds each subscriber's asyncio queue
(the ``/events`` stream). Given an
:class:`~.log.ActivityLog`, it also logs each record queued, started and ended, each
command line as it starts and each output line.
"""

import asyncio
import itertools
import re
import secrets
import threading
import time
from collections import deque

from .command import Job
from .log import ActivityLog, level_of

QUEUED, RUNNING, DONE, FAILED, CANCELLED = (
    "queued",
    "running",
    "done",
    "failed",
    "cancelled",
)
FINAL = (DONE, FAILED, CANCELLED)
PROGRESS = re.compile(r": \d+/\d+ \S+ +(\d{1,3})% \|")
"""A :class:`zephyr.progress.Progress` line; the group is its percentage."""


def parse_progress(line: str) -> float | None:
    """How far a progress line says its step is (0..1), or None for another line."""
    found = PROGRESS.search(line)
    return None if found is None else min(int(found.group(1)), 100) / 100


KEEP_HEAD, KEEP_TAIL = 2_000, 20_000
"""Log lines a record keeps: its first and its most recent (the rest are dropped)."""


def dropped(count: int) -> str:
    """The line standing for *count* dropped log lines."""
    return f"… {count} lines dropped …"


DROPPED = re.compile(r"^… \d+ lines dropped …$")
"""A :func:`dropped` line."""
SNIPPETS_KEPT = 50
"""Validation snippets a record keeps (one per scored epoch): the most recent."""


class JobRecord:
    """A chain of *jobs* under *label*: its state, the log of every job in it (the
    first *keep_head* lines and the last *keep_tail*), and the progress of the
    running one."""

    def __init__(
        self,
        id: str,
        jobs: list[Job],
        label: str,
        keep_head: int = KEEP_HEAD,
        keep_tail: int = KEEP_TAIL,
    ) -> None:
        if not jobs:
            raise ValueError("a chain needs at least one job")
        self.id, self.jobs, self.label = id, list(jobs), label
        self.state = QUEUED
        self.current = 0
        self.progress: float | None = None
        self.returncode: int | None = None
        self._keep_head = keep_head
        self._head: list[str] = []
        self._tail: deque[str] = deque(maxlen=keep_tail)
        self.total = 0
        """Lines logged, the dropped ones included (``next`` of the log route)."""
        self.seq = 0
        """Its place among the server's records (the manager sets it)."""
        self.cancelling = False
        """Cancel was asked: no later step starts (set under the manager's lock)."""
        self.snippets: deque[dict] = deque(maxlen=SNIPPETS_KEPT)
        """The last validation snippets a ``run`` printed (never saved anywhere)."""
        self.created = time.time()
        self.started: float | None = None
        """When its first step started (``time.monotonic``)."""
        self._states = [QUEUED] * len(self.jobs)

    def add_line(self, line: str) -> None:
        if len(self._head) < self._keep_head:
            self._head.append(line)
        else:
            self._tail.append(line)
        self.total += 1

    @property
    def lines(self) -> list[str]:
        """The kept log: the first lines, one :func:`dropped` marker if any were,
        then the most recent."""
        return self.log_from(0)

    def log_from(self, start: int) -> list[str]:
        """The kept log from line *start* (counting the dropped lines): a *start*
        among the dropped gets a marker for those from it, then the kept rest."""
        start = max(start, 0)
        tail_start = self.total - len(self._tail)
        head = self._head[start:]
        gap = tail_start - max(start, len(self._head))
        marker = [dropped(gap)] if gap > 0 else []
        tail = list(self._tail)[max(start - tail_start, 0) :]
        return [*head, *marker, *tail]

    @property
    def job(self) -> Job:
        """The running job, or the one the chain stopped at."""
        return self.jobs[self.current]

    def states(self) -> list[str]:
        """Each job's state, in order."""
        return list(self._states)

    def to_json(self) -> dict:
        """The contract's ``Job``."""
        return {
            "id": self.id,
            "command": self.job.command,
            "command_line": " && ".join(job.command_line() for job in self.jobs),
            "label": self.label,
            "state": self.state,
            "progress": self.progress,
            "returncode": self.returncode,
        }


class JobManager:
    """Every :class:`JobRecord` of the server, the poll thread and the subscribers."""

    def __init__(
        self,
        interval: float = 0.2,
        keep_head: int = KEEP_HEAD,
        keep_tail: int = KEEP_TAIL,
        log: ActivityLog | None = None,
    ) -> None:
        self.interval = interval
        self.activity = log
        """Where records, command lines and output are logged too, if anywhere."""
        self._keep = (keep_head, keep_tail)
        self._records: dict[str, JobRecord] = {}
        self._prefix = secrets.token_hex(3)
        """Starts every id, so a restarted server's ids differ from its old ones."""
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, object]]
        ] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def submit(self, jobs: list[Job], label: str) -> JobRecord:
        """Queue *jobs* to run in order under *label*; the record, at once."""
        with self._lock:
            seq = next(self._ids)
            record = JobRecord(f"j{self._prefix}-{seq}", jobs, label, *self._keep)
            record.seq = seq
            self._records[record.id] = record
            self._note(record, "app", f"Queued: {label}")
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
            self._tick()
            return record

    def get(self, id: str) -> JobRecord | None:
        return self._records.get(id)

    def all(self) -> list[JobRecord]:
        """Every record, newest first."""
        with self._lock:
            return sorted(self._records.values(), key=lambda r: -r.seq)

    def log(self, id: str, start: int = 0) -> tuple[list[str], int]:
        """The record's kept log lines from *start* (:meth:`JobRecord.log_from`),
        and the number of lines logged, dropped ones included (the next *start*)."""
        with self._lock:
            record = self._records[id]
            return record.log_from(start), record.total

    def cancel(self, id: str, timeout: float = 15) -> JobRecord:
        """Stop the record: a queued one never starts, a running one's process tree
        is killed (again, harder, if it outlives *timeout*) and no later step of it
        starts. The record: ``cancelled`` unless it had ended already, or still
        ``running`` while its process will not die (the poll ends it when it does)."""
        with self._lock:
            record = self._records[id]
            if record.state == QUEUED:
                self._finish(record, CANCELLED, None)
                return record
            if record.state != RUNNING:
                return record
            record.cancelling = True
            job = record.job
            job.cancel()
        for force in (False, True):
            if force:
                job.cancel(force=True)
            job.wait(timeout)
            with self._lock:
                self._advance(record)
                if record.state != RUNNING:
                    break
        return record

    def wait(self, id: str, timeout: float | None = None) -> JobRecord:
        """Block until the record ends (tests and scripts)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        record = self._records[id]
        while record.state not in FINAL:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"job {id} ({record.label}) still {record.state}")
            time.sleep(min(self.interval, 0.05))
        return record

    def close(self) -> None:
        """Stop the poll thread and every job still running (the server stops)."""
        self._stop.set()
        for record in self.all():
            if record.state in (QUEUED, RUNNING):
                self.cancel(record.id)

    def subscribe(self, id: str) -> tuple[asyncio.Queue, list[tuple[str, dict]]]:
        """A queue of ``(event, data)`` for the record, from the running event loop,
        and the backlog to send first: its log so far, then its state. ``None`` on
        the queue follows the final state."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            record = self._records[id]
            backlog = [("log", {"line": line}) for line in record.lines]
            backlog += [("snippets", s) for s in record.snippets]
            backlog.append(("state", record.to_json()))
            if record.state in FINAL:
                queue.put_nowait(None)
            else:
                self._subscribers.setdefault(id, []).append((loop, queue))
        return queue, backlog

    def unsubscribe(self, id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            subscribers = self._subscribers.get(id, [])
            self._subscribers[id] = [s for s in subscribers if s[1] is not queue]

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            with self._lock:
                self._tick()

    def _tick(self) -> None:
        running = [r for r in self._records.values() if r.state == RUNNING]
        for record in running:
            self._advance(record)
        if not any(r.state == RUNNING for r in self._records.values()):
            queued = [r for r in self._records.values() if r.state == QUEUED]
            if queued:
                record = min(queued, key=lambda r: r.seq)
                self._start(record)

    def _start(self, record: JobRecord) -> None:
        if record.state == CANCELLED:
            return
        if record.cancelling:  # no step of a cancelled chain starts
            self._finish(record, CANCELLED, None)
            return
        record.state, record.progress = RUNNING, None
        record._states[record.current] = RUNNING
        if record.started is None:
            record.started = time.monotonic()
            self._note(record, "app", f"Started: {record.label}")
        self._note(record, "command", record.job.command_line())
        try:
            record.job.start()
        except OSError as exc:
            self._line(record, f"could not start `{record.job.command_line()}`: {exc}")
            self._finish(record, FAILED, None)
            return
        self._emit(record, "state", record.to_json())

    def _advance(self, record: JobRecord) -> None:
        """Drain the running job's output; on its exit, start the next or finish."""
        job = record.job
        for kind, payload in job.poll():
            if kind == "log":
                self._line(record, payload)
            elif kind == "snippets":
                record.snippets.append(payload)
                self._emit(record, "snippets", payload)
            elif kind == "exit":
                if job.cancelled:
                    self._finish(record, CANCELLED, payload)
                elif payload != 0:
                    self._finish(record, FAILED, payload)
                elif record.current + 1 < len(record.jobs):
                    record._states[record.current] = DONE
                    record.current += 1
                    if record.cancelling:  # cancelled as this step ended
                        self._finish(record, CANCELLED, None)
                    else:
                        self._start(record)
                else:
                    self._finish(record, DONE, 0)
                return

    def _line(self, record: JobRecord, line: str) -> None:
        record.add_line(line)
        self._note(record, "output", line, level_of(line))
        self._emit(record, "log", {"line": line})
        progress = parse_progress(line)
        if progress is not None and progress != record.progress:
            record.progress = progress
            self._emit(record, "progress", {"progress": progress})

    def _finish(self, record: JobRecord, state: str, returncode: int | None) -> None:
        record.state, record.returncode = state, returncode
        record._states[record.current] = state
        for k in range(record.current + 1, len(record.jobs)):
            record._states[k] = CANCELLED
        if state == DONE:
            took = time.monotonic() - (record.started or time.monotonic())
            self._note(record, "app", f"Finished: {record.label} in {took:.1f} s")
        elif state == FAILED:
            code = "" if returncode is None else f" (exit {returncode})"
            why = next(
                (
                    line.strip()
                    for line in reversed(record.lines)
                    if line.strip() and not DROPPED.match(line)
                ),
                None,
            )  # the command's last words: what went wrong, said in the error
            text = f"Failed: {record.label}{code}" + (f": {why}" if why else "")
            self._note(record, "app", text, "error")
        else:
            self._note(record, "app", f"Cancelled: {record.label}", "warning")
        self._emit(record, "state", record.to_json())
        for loop, queue in self._subscribers.pop(record.id, []):
            _put(loop, queue, None)

    def _note(
        self, record: JobRecord, source: str, text: str, level: str = "info"
    ) -> None:
        if self.activity is not None:
            self.activity.add(source, text, level=level, job=record.id)

    def _emit(self, record: JobRecord, event: str, data: dict) -> None:
        for loop, queue in self._subscribers.get(record.id, []):
            _put(loop, queue, (event, data))


def _put(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, item) -> None:
    try:
        loop.call_soon_threadsafe(queue.put_nowait, item)
    except RuntimeError:  # the subscriber's loop has closed
        pass

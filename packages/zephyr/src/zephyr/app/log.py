"""The activity log: what the app did, the command lines it ran and what they printed.

An :class:`ActivityLog` keeps the last :data:`KEEP` entries (the contract's
``LogEntry``) in memory, numbered from 1, and feeds each subscriber's asyncio queue
(the ``/log/events`` stream). The :class:`~.jobs.JobManager` adds the command lines
and output as it reads them; a job's full log stays in its record (``/jobs/{id}/log``),
which an entry names by ``job``. :meth:`ActivityLog.close` ends every stream, so an
open log viewer never holds the server's exit.
"""

import asyncio
import re
import threading
from collections import deque
from datetime import UTC, datetime

KEEP = 5_000
"""Entries kept: the most recent."""
SOURCES = ("app", "command", "output")
LEVELS = ("info", "warning", "error")
ERROR = re.compile(r"^\s*(?:Traceback\b|[A-Za-z_.]*Error:|error\b)", re.IGNORECASE)
WARNING = re.compile(r"warn(?:ing)?\b", re.IGNORECASE)


def level_of(line: str) -> str:
    """A command's output line as the log ranks it: ``error`` for a traceback or a
    line starting ``...Error:`` / ``error``, ``warning`` when it says so, else
    ``info``."""
    if ERROR.search(line):
        return "error"
    if WARNING.search(line):
        return "warning"
    return "info"


class ActivityLog:
    """The last *keep* entries and the subscribers of the stream."""

    def __init__(self, keep: int = KEEP) -> None:
        self._entries: deque[dict] = deque(maxlen=keep)
        self._seq = 0
        self._lock = threading.Lock()
        self.subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self.closed = False

    def add(
        self, source: str, text: str, *, level: str = "info", job: str | None = None
    ) -> dict:
        """Log *text* from *source* (``app``, ``command`` or ``output``)."""
        if source not in SOURCES or level not in LEVELS:
            raise ValueError(f"no log source {source!r} or level {level!r}")
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "time": datetime.now(UTC).isoformat(),
                "source": source,
                "level": level,
                "text": text,
                "job": job,
            }
            self._entries.append(entry)
            for loop, queue in self.subscribers:
                _put(loop, queue, entry)
        return entry

    def since(self, after: int) -> tuple[list[dict], int]:
        """The kept entries numbered above *after*, and the newest number (the next
        *after*). An *after* beyond the newest (a restarted server's) gets them all."""
        with self._lock:
            return self._after(after), self._seq

    def _after(self, after: int | None) -> list[dict]:
        if after is None:
            return []
        if after > self._seq:
            after = 0
        return [e for e in self._entries if e["seq"] > after]

    def subscribe(self, after: int | None = None) -> tuple[asyncio.Queue, list[dict]]:
        """A queue of new entries for the running event loop, and the kept entries
        after *after* to send first (none for None); ``None`` on the queue ends it."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            backlog = self._after(after)
            if self.closed:
                queue.put_nowait(None)
            else:
                self.subscribers.append((loop, queue))
        return queue, backlog

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self.subscribers = [s for s in self.subscribers if s[1] is not queue]

    def close(self) -> None:
        """End every stream, now and later (the server stops)."""
        with self._lock:
            self.closed = True
            for loop, queue in self.subscribers:
                _put(loop, queue, None)
            self.subscribers = []


def _put(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, item) -> None:
    try:
        loop.call_soon_threadsafe(queue.put_nowait, item)
    except RuntimeError:  # the subscriber's loop has closed
        pass

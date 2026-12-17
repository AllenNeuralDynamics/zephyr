"""The browser app's job manager: chains of local jobs, their logs, progress and
events. A :class:`Script` job runs a line of Python instead of a ``zephyr`` command,
so nothing is trained."""

import asyncio
import io
import subprocess
import sys
import threading
import time

import pytest

from zephyr.app.command import Job
from zephyr.app.jobs import JobManager, parse_progress
from zephyr.progress import Progress


class Script(Job):
    """A job running ``python -c code`` (named ``clips`` to pass the command check)."""

    def __init__(self, code: str, cwd) -> None:
        super().__init__("clips", [], cwd)
        self.code = code

    def command_line(self) -> str:
        return f"python -c {self.code!r}"

    def start(self) -> "Script":
        options: dict = {}
        if sys.platform == "win32":
            options["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        else:
            options["start_new_session"] = True
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", self.code],
            cwd=self.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **options,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        return self


@pytest.fixture
def manager():
    jobs = JobManager(interval=0.05)
    yield jobs
    jobs.close()


def test_a_chain_runs_in_order(manager, tmp_path):
    out = tmp_path / "order.txt"
    first = f"open(r'{out}', 'a').write('1'); print('first')"
    second = f"open(r'{out}', 'a').write('2'); print('second')"
    record = manager.submit([Script(first, tmp_path), Script(second, tmp_path)], "Two")
    assert record.state in {"queued", "running"}
    manager.wait(record.id, 30)
    assert record.state == "done"
    assert record.returncode == 0
    assert out.read_text() == "12"
    assert record.lines == ["first", "second"]
    assert [job.returncode for job in record.jobs] == [0, 0]
    assert manager.get(record.id) is record
    assert manager.all()[0] is record


def test_a_failing_first_job_cancels_the_rest(manager, tmp_path):
    marker = tmp_path / "ran.txt"
    failing = "print('about to fail'); raise SystemExit(3)"
    record = manager.submit(
        [
            Script(failing, tmp_path),
            Script(f"open(r'{marker}', 'w').write('x')", tmp_path),
        ],
        "Fails",
    )
    manager.wait(record.id, 30)
    assert record.state == "failed"
    assert record.returncode == 3
    assert record.states() == ["failed", "cancelled"]
    assert not marker.exists()
    lines, nxt = manager.log(record.id, 0)
    assert "about to fail" in lines
    assert nxt == len(record.lines)
    assert record.to_json()["state"] == "failed"


def test_cancel_stops_a_running_job(manager, tmp_path):
    record = manager.submit(
        [Script("import time; print('up', flush=True); time.sleep(60)", tmp_path)],
        "Slow",
    )
    deadline = time.monotonic() + 30
    while record.state != "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert record.state == "running"
    started = time.monotonic()
    manager.cancel(record.id)
    assert record.state == "cancelled"
    assert time.monotonic() - started < 20
    assert not record.jobs[0].running


def test_cancel_a_queued_record_never_starts_it(manager, tmp_path):
    slow = manager.submit([Script("import time; time.sleep(60)", tmp_path)], "Slow")
    queued = manager.submit([Script("print('never')", tmp_path)], "Queued")
    assert queued.state == "queued"
    manager.cancel(queued.id)
    assert queued.state == "cancelled"
    assert queued.jobs[0].process is None
    manager.cancel(slow.id)


def test_cancel_after_a_step_exits_but_before_the_poll_starts_no_next_step(tmp_path):
    jobs = JobManager(interval=3600)  # the poll thread never ticks: the window stays
    try:
        marker = tmp_path / "second.txt"
        first = Script("print('first')", tmp_path)
        second = Script(f"open(r'{marker}', 'w').write('x')", tmp_path)
        record = jobs.submit([first, second], "Two")
        assert record.state == "running"
        first.wait(30)  # it exited 0; nothing has polled it
        assert first.returncode == 0 and not first.running
        jobs.cancel(record.id)
        assert record.state == "cancelled"
        assert record.states() == ["done", "cancelled"]
        assert second.process is None
        time.sleep(0.3)
        assert not marker.exists()
    finally:
        jobs.close()


class Stubborn(Script):
    """A job whose cancel kills nothing (a process that will not die at once)."""

    def cancel(self, force: bool = False) -> None:
        self.cancelled = True


def test_a_cancel_that_does_not_reap_the_process_reports_the_truth(manager, tmp_path):
    stubborn = Stubborn("import time; time.sleep(1.5)", tmp_path)
    record = manager.submit([stubborn], "Stubborn")
    queued = manager.submit([Script("print('next')", tmp_path)], "Next")
    manager.cancel(record.id, timeout=0.1)
    assert stubborn.running
    assert record.state == "running"  # not "cancelled" while its process lives
    assert queued.state == "queued" and queued.jobs[0].process is None
    manager.wait(record.id, 30)
    assert record.state == "cancelled"
    manager.wait(queued.id, 30)
    assert queued.state == "done"


def test_a_long_log_keeps_its_first_and_last_lines_with_one_marker(tmp_path):
    jobs = JobManager(interval=0.05, keep_head=3, keep_tail=4)
    try:
        code = "for k in range(20): print(f'line {k}')"
        record = jobs.submit([Script(code, tmp_path)], "Long")
        jobs.wait(record.id, 30)
        first = [f"line {k}" for k in range(3)]
        last = [f"line {k}" for k in range(16, 20)]
        assert record.lines == [*first, "… 13 lines dropped …", *last]
        assert jobs.log(record.id, 0) == (record.lines, 20)
        assert jobs.log(record.id, 2) == (["line 2", *record.lines[3:]], 20)
        # a start inside the dropped stretch: the marker, then the kept rest
        assert jobs.log(record.id, 10) == (["… 6 lines dropped …", *last], 20)
        assert jobs.log(record.id, 17) == (last[1:], 20)
        assert jobs.log(record.id, 20) == ([], 20)

        async def backlog():
            _queue, lines = jobs.subscribe(record.id)
            return [data["line"] for kind, data in lines if kind == "log"]

        assert asyncio.run(backlog()) == record.lines
    finally:
        jobs.close()


def test_a_progress_line_sets_progress(manager, tmp_path):
    progress = Progress("decoding", 10, "frames", stream=io.StringIO())
    progress.done = 4
    line = progress.line(time.perf_counter())
    assert parse_progress(line) == 0.4
    assert (
        parse_progress("  predicting: 10/10 windows 100% | 3 windows/s | 0:01 ") == 1.0
    )
    assert parse_progress("loaded 40 clips") is None
    code = f"import time; print({line!r}, flush=True); time.sleep(0.5)"
    record = manager.submit([Script(code, tmp_path)], "Progress")
    manager.wait(record.id, 30)
    assert record.progress == 0.4


def test_events_reach_subscribers_and_end_with_the_final_state(manager, tmp_path):
    async def collect():
        record = manager.submit(
            [Script("import time; time.sleep(0.3); print('hello')", tmp_path)], "Hi"
        )
        queue, backlog = manager.subscribe(record.id)
        events = list(backlog)
        while True:
            item = await asyncio.wait_for(queue.get(), 30)
            if item is None:
                break
            events.append(item)
        manager.unsubscribe(record.id, queue)
        return events

    events = asyncio.run(collect())
    kinds = [kind for kind, _ in events]
    assert ("log", {"line": "hello"}) in events
    assert kinds[-1] == "state"
    assert events[-1][1]["state"] == "done"


def test_a_clip_that_fails_still_ends_the_progress_line(monkeypatch, tmp_path):
    from zephyr import preprocess
    from zephyr.progress import PartsProgress

    closed = []
    monkeypatch.setattr(PartsProgress, "close", lambda self: closed.append(self))
    monkeypatch.setattr(preprocess.features, "lookup", lambda *a: None)
    monkeypatch.setattr(preprocess.features, "prefix", lambda clip, params: clip)

    def fails(clip, *a, **k):
        raise ValueError(f"{clip}: cannot decode")

    monkeypatch.setattr(preprocess, "preprocess_clip", fails)
    params = type("Params", (), {"target_size": (64, 48), "select_fs": 30.0})()
    params.output_fs = 30.0
    with pytest.raises(ValueError, match="cannot decode"):
        preprocess.preprocess_clips(["a", "b"], params, tmp_path, workers=2)
    assert len(closed) == 1


def test_clips_decoding_side_by_side_report_progress_from_the_first_frames():
    from zephyr.progress import PartsProgress

    out = io.StringIO()
    progress = PartsProgress("decoding", 3, "frames", stream=out)
    progress.expect(1000)  # the first clip starts: the others count as much
    assert progress.total == 3000
    progress.add(600)
    progress.expect(2000)
    assert progress.total == 4500  # 3000 known, the third as their mean
    progress.expect(3000)
    progress.add(5400)
    fractions = [parse_progress(line) for line in out.getvalue().splitlines()]
    assert fractions and None not in fractions
    assert (
        fractions == sorted(fractions) and fractions[0] < 0.5 and fractions[-1] == 1.0
    )


def test_job_ids_differ_between_servers_and_list_newest_first(tmp_path):
    first, second = JobManager(interval=3600), JobManager(interval=3600)
    try:
        records = [
            first.submit([Script("import time; time.sleep(60)", tmp_path)], f"{k}")
            for k in range(11)
        ]
        other = second.submit([Script("pass", tmp_path)], "other")
        assert len({r.id for r in records}) == 11
        assert other.id not in {r.id for r in records}  # a restarted server's ids
        assert first.all() == records[::-1]
    finally:
        first.close()
        second.close()

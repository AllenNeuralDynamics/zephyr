"""The browser-served app: a project, run from a browser on this machine or over SSH.

A FastAPI server (:mod:`.server`) owns the project and runs every step as a ``zephyr``
command in a local child process (:mod:`.jobs`); the browser only shows it. It binds
``127.0.0.1`` and every ``/api`` call needs the token in the printed link; from another
machine, ``ssh -L 8000:localhost:8000 host`` then open the link. Needs the ``app``
extra (FastAPI, uvicorn); this module does not.

CLI
---
    zephyr app                         # choose or create a project in the browser
    zephyr app my-project/             # a project folder (made one when new)
    zephyr app --no-browser --port 8123   # print the link only (remote use)
"""

import argparse
import errno
import secrets
import socket
import threading
import webbrowser
from pathlib import Path

from .state import config_path

APP_HINT = (
    "zephyr app needs the `app` extra: "
    '`uv tool install --python 3.12 "zephyr-breathing[app,gpu]" '
    "--torch-backend auto`, "
    "or `uv sync --extra app` in a clone"
)
TRIES = 10
"""Ports after a busy one tried before giving up."""


def need_app() -> None:
    """Exit with how to install the ``app`` extra if it is missing."""
    from importlib.util import find_spec

    if find_spec("fastapi") is None or find_spec("uvicorn") is None:
        raise SystemExit(APP_HINT)


NO_IPV6 = (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT)
"""Errors binding ``::1`` that mean this machine has no IPv6 loopback."""


def _bind(family: int, host: str, port: int) -> socket.socket:
    sock = socket.socket(family)
    try:
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    return sock


def _bind_all(host: str, port: int) -> list[socket.socket]:
    """Sockets bound to *host*:*port*, and to ``[::1]``:*port* for the default
    ``127.0.0.1`` unless this machine has no IPv6 loopback. ``OSError`` when either
    address is taken, with nothing left open."""
    sockets = [_bind(socket.AF_INET6 if ":" in host else socket.AF_INET, host, port)]
    if host == "127.0.0.1" and socket.has_ipv6:
        try:
            sockets.append(_bind(socket.AF_INET6, "::1", port))
        except OSError as exc:
            if exc.errno not in NO_IPV6:
                sockets[0].close()
                raise
    return sockets


def listening(host: str, port: int) -> tuple[list[socket.socket], int]:
    """Sockets bound to *host* on *port*, or on the first of the next :data:`TRIES`
    free there, saying which were taken; and that port. For ``127.0.0.1`` also
    ``::1`` when this machine has it, so ``ssh -L 8000:localhost:8000`` reaches the
    server where ``localhost`` is IPv6 first (Windows' OpenSSH server): a port taken
    on either address is taken, or the tunnel could hand the link to another program.
    """
    for candidate in range(port, port + TRIES + 1):
        try:
            return _bind_all(host, candidate), candidate
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):  # EACCES: reserved
                raise SystemExit(f"cannot listen on {host}:{candidate}: {exc}") from exc
            print(f"port {candidate} is taken")
    raise SystemExit(f"ports {port} to {port + TRIES} are all taken; give --port")


def make_server(app):
    """The uvicorn server for *app*: it ends the log's streams as it starts stopping
    (uvicorn waits for open responses), and stops the jobs before it re-raises the
    signal it caught (a Ctrl+Break re-raised ends the process before any ``finally``
    of ours)."""
    import contextlib

    import uvicorn

    state = app.state.zephyr

    class Server(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):
            with super().capture_signals():
                try:
                    yield
                finally:
                    state.jobs.close()

        async def shutdown(self, sockets=None):
            state.log.close()
            await super().shutdown(sockets)

    return Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))


def _serve(app, sockets: list[socket.socket]) -> None:
    """Serve *app* until Ctrl+C, then stop its jobs whatever happened: an open job
    stream holds the exit 2 s at most (the log's ends at once), and a second Ctrl+C
    (which skips the app's shutdown) still kills the jobs, whose process groups the
    terminal never signals."""
    try:
        make_server(app).run(sockets=sockets)
    finally:
        app.state.zephyr.jobs.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path", nargs="?", type=Path, help="Project folder (made a project when new)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on.")
    parser.add_argument("--port", type=int, default=8000, help="Port (default 8000).")
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the link, open nothing."
    )
    args = parser.parse_args(argv)
    need_app()
    from .project import Project
    from .server import create_app
    from .state import AppState

    state = AppState(
        project=None, token=secrets.token_urlsafe(24), recent_file=config_path()
    )
    if args.path is not None:
        state.open_project(args.path, create=not Project.exists(args.path))
    sockets, port = listening(args.host, args.port)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{shown}:{port}/?token={state.token}"
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"listening on {args.host}: anyone who can reach it with the link can use it"
        )
    print(f"zephyr app: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    _serve(create_app(state), sockets)

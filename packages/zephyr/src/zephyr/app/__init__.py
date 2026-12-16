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
import secrets
import socket
import threading
import webbrowser
from pathlib import Path

from .state import config_path

APP_HINT = (
    "zephyr app needs the `app` extra: `uv sync --extra app` in a clone, or "
    "`pip install 'zephyr[app]'`"
)
TRIES = 10
"""Ports after a busy one tried before giving up."""


def need_app() -> None:
    """Exit with how to install the ``app`` extra if it is missing."""
    from importlib.util import find_spec

    if find_spec("fastapi") is None or find_spec("uvicorn") is None:
        raise SystemExit(APP_HINT)


def free_port(host: str, port: int) -> int:
    """*port*, or the first of the next :data:`TRIES` free on *host*, saying which
    were taken."""
    for candidate in range(port, port + TRIES + 1):
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
            try:
                s.bind((host, candidate))
            except OSError:
                print(f"port {candidate} is taken")
                continue
        return candidate
    raise SystemExit(f"ports {port} to {port + TRIES} are all taken; give --port")


def listening(host: str, port: int) -> list[socket.socket]:
    """Sockets bound to *host*:*port*; for ``127.0.0.1`` also ``::1`` when this
    machine has it, so ``ssh -L 8000:localhost:8000`` reaches the server where
    ``localhost`` is IPv6 first (Windows' OpenSSH server)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    first = socket.socket(family)
    first.bind((host, port))
    sockets = [first]
    if host == "127.0.0.1" and socket.has_ipv6:
        extra = socket.socket(socket.AF_INET6)
        try:
            extra.bind(("::1", port))
        except OSError:
            extra.close()
        else:
            sockets.append(extra)
    return sockets


def _serve(app, host: str, port: int) -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    server.run(sockets=listening(host, port))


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
    from ..gui.project import Project
    from .server import create_app
    from .state import AppState

    state = AppState(
        project=None, token=secrets.token_urlsafe(24), recent_file=config_path()
    )
    if args.path is not None:
        state.open_project(args.path, create=not Project.exists(args.path))
    port = free_port(args.host, args.port)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{shown}:{port}/?token={state.token}"
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"listening on {args.host}: anyone who can reach it with the link can use it"
        )
    print(f"zephyr app: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    _serve(create_app(state), args.host, port)

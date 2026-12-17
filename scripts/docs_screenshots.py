"""Take the documentation's screenshots (docs/assets/screens/) from the served app.

Makes a small synthetic project (videos of a breathing snout with a thermistor, named
as in the tutorial: ``recordings/mouse01_session1.mp4`` beside
``mouse01_session1_timestamps.parquet`` and ``mouse01_session1_thermistor.parquet``,
mapped by a ``[derive]`` table), trains a tiny network on it on the CPU, starts
``zephyr app --no-browser`` on a free port and drives it in a headless browser
(Playwright), saving one picture per step of both paths at a fixed viewport. Needs
ffmpeg, the built front end (``cd app && npm ci && npm run build``) and the ``app``
extra and ``docs`` group:

    uv sync --all-packages --extra cpu --extra app --group docs
    uv run playwright install chromium
    uv run python scripts/docs_screenshots.py [--workdir DIR] [--out DIR]

The New clip list shot shows the recordings folder's path, so give ``--workdir`` a
short neutral path (``C:/zephyr-docs``, ``/tmp/zephyr-docs``) rather than your home.

The tours are marked seen (the server's settings live in a folder of the workdir, never
the user's), so no card covers a shot. Takes a few minutes.
"""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

VIEWPORT = {"width": 1440, "height": 900}
HOST_SHOWN = "lab-workstation"
QUALITY = 85
"""WebP quality: small UI text stays sharp, a screen is well under 100 kB."""
FPS = 120
SECONDS = 30.0
SIZE = (160, 120)
"""Each video's frame (width, height)."""
CROP = 48
"""The crop's side, in pixels."""
SNOUTS = {1: (70, 58), 2: (88, 62), 3: (80, 52), 4: (74, 66), 5: (92, 56), 6: (84, 60)}
"""Where each labelled mouse's snout is (x, y), one session each: the animal sits a
little differently each time. Mice 1-4 train, 5 stops training early, 6 is the test."""
NEW = {7: (78, 54), 8: (90, 64)}
"""The new mice's snouts: videos and timestamps only, measured with the network."""
DERIVE = {
    "pattern": "(?P<group>.+)",
    "timestamps": "{stem}_timestamps.parquet",
    "thermistor": "{stem}_thermistor.parquet",
}
"""How the tutorial's file names map to each video's files; the whole name is the
session."""


def stem(mouse: int) -> str:
    return f"mouse{mouse:02d}_session1"


TOURS = {"offered": True, "auto": False, "seen": []}
EXPERIMENT = """seeds = [1]
output_dir = "../runs/example"
features_dir = "../cache"
device = "cpu"
amp = "off"
num_workers = 0

[[fold]]
name = "fold"
[[fold.train]]
clips = "../clips.toml"
groups = ["mouse01_session1", "mouse02_session1", "mouse03_session1", "mouse04_session1"]
[fold.val]
clips = "../clips.toml"
groups = ["mouse05_session1"]
[fold.test]
held_out = { clips = "../clips.toml", groups = ["mouse06_session1"] }

[fold.train_params]
epochs = 5
steps_per_epoch = 25
window = 256
batch_size = 4
warmup_steps = 1
score_every = 1
min_epochs = 0
val_windows = 4
infer_window = 512
frame_chunk = 64
head_thresholds = [0.05, 0.3, 0.6]
"""

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--workdir", type=Path, help="Where the project is made (a temp dir)."
)
parser.add_argument("--out", type=Path, default=Path("docs/assets/screens"))
args = parser.parse_args()

ZEPHYR = shutil.which("zephyr", path=str(Path(sys.executable).parent))
if not ZEPHYR or not shutil.which("ffmpeg"):
    raise SystemExit("needs the zephyr command (uv run) and ffmpeg on the PATH")


def breathing(seconds: float, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A breathing signal sampled at 1 kHz: its times and its phase (radians), the rate
    wandering around *rate* Hz."""
    rng = np.random.default_rng(seed)
    t = np.arange(-1.0, seconds + 1.0, 1e-3)
    slow = np.sin(2 * np.pi * t / rng.uniform(8, 14) + rng.uniform(0, 6))
    hz = rate + 1.2 * slow + 0.3 * np.sin(2 * np.pi * t / 2.7)
    return t, np.cumsum(2 * np.pi * hz * 1e-3)


def write_video(path: Path, frames: np.ndarray) -> None:
    height, width = frames.shape[1:]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray"]
        + ["-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0"]
        + ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
        input=frames.tobytes(),
        check=True,
    )


def make_clip(folder: Path, group: int, snout: tuple[int, int], sensor: bool) -> None:
    """One session's face video, its timestamps and (with *sensor*) its thermistor."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(group)
    t, phase = breathing(SECONDS, rng.uniform(3.0, 4.5), group)
    times = 100.0 + np.arange(int(SECONDS * FPS)) / FPS
    inhale = np.sin(np.interp(times - 100.0, t, phase))
    width, height = SIZE
    yy, xx = np.mgrid[:height, :width].astype(float)
    x, y = snout
    face = 55 + 60 * np.exp(-(((xx - x + 25) / 55) ** 2 + ((yy - y + 5) / 40) ** 2))
    texture = rng.normal(0, 6, (height, width))
    nose = np.exp(-(((xx - x) / 9) ** 2 + ((yy - y) / 7) ** 2))
    nostrils = sum(
        np.exp(-(((xx - x - dx) / 2.5) ** 2 + ((yy - y - 3) / 2) ** 2))
        for dx in (-4, 4)
    )
    base = face + texture + 70 * nose - 40 * nostrils
    move = (35 * nose - 30 * nostrils)[None] * inhale[:, None, None]
    noise = rng.normal(0, 2, (len(times), height, width))
    frames = np.clip(base[None] + move + noise, 0, 255).astype(np.uint8)
    name = stem(group)
    write_video(folder / f"{name}.mp4", frames)
    pd.DataFrame({"Time": times}).to_parquet(folder / f"{name}_timestamps.parquet")
    if sensor:
        keep = slice(None, None, 2)  # 500 Hz
        signal = 500 + 100 * np.sin(phase[keep]) + rng.normal(0, 4, phase[keep].shape)
        pd.DataFrame({"Time": 100.0 + t[keep], "Signal": signal}).to_parquet(
            folder / f"{name}_thermistor.parquet"
        )


def zephyr(*argv: str) -> None:
    print("$ zephyr", *argv, flush=True)
    subprocess.run([ZEPHYR, *argv], check=True)


def make_project(work: Path) -> Path:
    """The project: a clip list with its crops, an experiment and a trained run."""
    for group, snout in SNOUTS.items():
        make_clip(work / "recordings", group, snout, sensor=True)
    for group, snout in NEW.items():
        make_clip(work / "new-videos", group, snout, sensor=False)
    root = work / "mouse-breathing"
    (root / "experiments").mkdir(parents=True)
    derive = "".join(f"{k} = {json.dumps(v)}\n" for k, v in DERIVE.items())
    lines = [f"[preprocess]\ntarget_size = {list(SIZE)}\n", f"[derive]\n{derive}"]
    for group, (x, y) in SNOUTS.items():
        box = [x - CROP // 2, y - CROP // 2, CROP, CROP]
        lines.append(
            f'[[clip]]\nvideo = "../recordings/{stem(group)}.mp4"\nbox = {box}\n'
        )
    (root / "clips.toml").write_text("\n".join(lines))
    (root / "experiments" / "example.toml").write_text(EXPERIMENT)
    frames = str(root / "frames")
    zephyr("annotate", str(root / "clips.toml"), "--prepare", "--frame-dir", frames)
    zephyr("preprocess", str(root / "clips.toml"), "--cache", str(root / "cache"))
    zephyr("run", str(root / "experiments" / "example.toml"))
    return root


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """``zephyr app --no-browser`` on *root*, its settings in *config*."""

    def __init__(self, root: Path, config: Path):
        env = os.environ | {"APPDATA": str(config), "XDG_CONFIG_HOME": str(config)}
        cmd = [ZEPHYR, "app", str(root), "--no-browser", "--port", str(free_port())]
        self.process = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        for line in self.process.stdout:
            print(line, end="")
            if found := re.search(r"(http://\S+)\?token=(\S+)", line):
                self.base, self.token = found.group(1).rstrip("/"), found.group(2)
                self.link = line.split(": ", 1)[1].strip()
                return
        raise SystemExit("zephyr app did not print its link")

    def call(self, method: str, route: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.base}/api/{route}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    def confirmed(self, route: str, answers: dict[str, dict]) -> dict:
        """``POST`` *route*, answering each ``409`` as the app's dialogs do."""
        body: dict = {}
        while True:
            try:
                return self.call("POST", route, body)
            except urllib.error.HTTPError as error:
                if error.code != 409:
                    raise
                body |= answers[json.loads(error.read())["reason"]]

    def follow(self, started: dict) -> None:
        job = started["job"]
        while job["state"] not in {"done", "failed", "cancelled"}:
            time.sleep(0.5)
            job = next(j for j in self.call("GET", "jobs") if j["id"] == job["id"])
        if job["state"] != "done":
            log = self.call("GET", f"jobs/{job['id']}/log")["lines"]
            raise SystemExit("\n".join([job["label"], *log[-30:]]))

    def stop(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)


def make_set(server: Server, root: Path, work: Path) -> None:
    """A Measure set of the new mice's videos with the run's network, one crop placed
    by hand, the other by Auto, predicted with quality control."""
    best = next((root / "runs").rglob("best.pt")).as_posix()
    body = {
        "name": "new-videos",
        "folder": (work / "new-videos").as_posix(),
        "timestamps": DERIVE["timestamps"],
        "checkpoint": best,
    }
    server.follow(server.call("POST", "measure/sets", body))
    first = server.call("GET", "measure/sets/new-videos")["videos"][0]
    x, y = NEW[7]
    server.call(
        "PUT", f"measure/sets/new-videos/boxes/{first['key']}", {"cx": x, "cy": y}
    )
    server.call("POST", "measure/sets/new-videos/boxes/auto")
    answers = {
        "predictions_exist": {"restart": True},
        "cache_space": {"confirm_cache": True},
    }
    server.follow(server.confirmed("measure/sets/new-videos/predict", answers))


def shoot(server: Server, out: Path, recordings: Path) -> list[str]:
    from playwright.sync_api import sync_playwright

    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)

        def neutral_host(route) -> None:
            # The status bar shows the server's computer name; the published shots
            # show a neutral one instead of the machine that made them.
            response = route.fetch()
            body = response.json()
            body["host"] = HOST_SHOWN
            route.fulfill(response=response, json=body)

        page.route("**/api/session", neutral_host)

        def grab(name: str, settle: float = 2.0) -> None:
            page.mouse.move(VIEWPORT["width"] - 2, VIEWPORT["height"] - 2)
            time.sleep(settle)
            png = out / f"{name}.png"
            page.screenshot(path=str(png))
            Image.open(png).save(out / f"{name}.webp", "WEBP", quality=QUALITY)
            png.unlink()
            shots.append(f"{name}.webp")
            print("shot", name, flush=True)

        def step(label: str) -> None:
            rail = page.get_by_role("navigation", name="Steps")
            rail.get_by_role("button", name=re.compile(label)).click()

        page.goto(server.link)
        page.get_by_text("Measure breathing in my videos").wait_for()
        grab("welcome")

        page.get_by_text("Measure breathing in my videos").click()
        for label, name in (
            ("Videos", "measure-videos"),
            ("Snout", "measure-snout"),
            ("Breathing", "measure-breathing"),
        ):
            step(label)
            grab(name, 3.0)

        page.locator('[data-tour="path-switch"] button', has_text="Train").click()
        for label, name in (
            ("Videos", "train-videos"),
            ("Snout", "train-snout"),
            ("Labels", "train-labels"),
            ("Split", "train-split"),
            ("Train", "train-run"),
            ("Results", "train-results"),
        ):
            step(label)
            if label == "Split":  # a new experiment, its sessions drawn
                page.get_by_placeholder(re.compile("held-out")).fill("first-network")
                page.get_by_role("button", name="Draw").click()
            grab(name, 3.0)

        # A new clip list of the recordings folder, its file names given.
        page.get_by_role("button", name=re.compile("^mouse-breathing")).click()
        page.get_by_role("menuitem", name=re.compile("New clip list")).click()
        path = page.get_by_label("Path", exact=True)
        path.fill(recordings.as_posix())
        path.press("Enter")
        page.get_by_text(re.compile("not match the pattern")).first.wait_for()
        if not page.get_by_label("Name pattern").is_visible():
            page.get_by_role("button", name="Other file names").click()
        for label, key in (
            ("Name pattern", "pattern"),
            ("Timestamps", "timestamps"),
            ("Breathing file", "thermistor"),
        ):
            page.get_by_label(label, exact=True).fill(DERIVE[key])
        page.get_by_text("every video has a sensor file").wait_for()
        grab("train-new-list", 3.0)
        browser.close()
    return shots


def main() -> None:
    work = args.workdir or Path(tempfile.mkdtemp(prefix="zephyr-screens-"))
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    root = make_project(work)
    args.out.mkdir(parents=True, exist_ok=True)
    server = Server(root, work / "config")
    try:
        server.call("PUT", "settings/tours", TOURS)
        make_set(server, root, work)
        shots = shoot(server, args.out, work / "recordings")
    finally:
        server.stop()
    print(f"{len(shots)} screens in {args.out} (project: {root})")


if __name__ == "__main__":
    main()

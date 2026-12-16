# Installation

Zephyr runs on Windows, macOS and Linux. Training wants a CUDA GPU. Everything else,
including the app, runs on any desktop.

## Quick install

To use zephyr without changing its code, you need two things: `uv` and `ffmpeg`.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It fetches
   Python for you.
2. Install `ffmpeg` (see [Requirements](#requirements)).
3. Install zephyr with the app, from the wheel of a
   [GitHub release](https://github.com/AllenNeuralDynamics/zephyr/releases):

    ```bash
    uv tool install "zephyr[app,gpu] @ <url of the .whl from the release>" --torch-backend auto
    ```

4. Start the app. It opens in your browser:

    ```bash
    zephyr app
    ```

`--torch-backend auto` picks the PyTorch build for your machine: CUDA where there is an
NVIDIA GPU, CPU elsewhere. uv marks the option as experimental; to choose yourself, give
`cpu` or a CUDA version such as `cu126` in place of `auto`.

To update, run the same command with the new release's wheel and `--force`. To remove
it, run `uv tool uninstall zephyr`.

To run the app on another machine and use it from yours, see
[the served app](reference/web-app.md).

## Requirements

- **[uv](https://docs.astral.sh/uv/)**, the package manager the repository is set up
  for. It installs Python 3.11 or newer if you have none.
- **`ffmpeg` and `ffprobe`** on your `PATH`. Zephyr decodes video with them.
- **A display**, for the desktop app only. Training, prediction, scoring and the served
  app (`zephyr app`, used from a browser) run headless.

??? tip "Installing ffmpeg"

    === "Windows"

        ```powershell
        winget install Gyan.FFmpeg
        ```

    === "macOS"

        ```bash
        brew install ffmpeg
        ```

    === "Linux"

        ```bash
        sudo apt-get install ffmpeg
        ```

    Check that it is found with `ffprobe -version`.

## Install from a clone

For working on zephyr itself, or for the commands at their latest state.

```bash
git clone https://github.com/AllenNeuralDynamics/zephyr
cd zephyr
```

Then pick the extras you need:

=== "GPU + app (recommended)"

    ```bash
    uv sync --locked --all-packages --extra gpu --extra ui
    ```

=== "CPU + app"

    ```bash
    uv sync --locked --all-packages --extra cpu --extra ui
    ```

=== "Headless GPU (cluster)"

    ```bash
    uv sync --locked --all-packages --extra gpu
    ```

=== "GPU server + served app"

    ```bash
    uv sync --locked --all-packages --extra gpu --extra app
    ```

A clone does not hold the served app's front end. Build it once, with
[Node](https://nodejs.org) 22 or newer (a released wheel already has it):

```bash
cd app && npm ci && npm run build
```

| Extra | Adds | Needed for |
| --- | --- | --- |
| `gpu` | PyTorch built for CUDA 12.6 | training and prediction on an NVIDIA GPU |
| `cpu` | PyTorch for CPU | machines without a GPU (`gpu` and `cpu` exclude each other) |
| `ui` | PySide6 and pyqtgraph | the app (`zephyr gui`) |
| `app` | FastAPI and uvicorn | the served app (`zephyr app`), used in a browser; needs no display |

Check the install:

```bash
uv run zephyr --help
uv run zephyr gui        # opens the app
uv run zephyr app        # opens the served app in your browser (the `app` extra)
```

!!! note "Run commands through `uv run`"
    `uv run zephyr ...` runs the command in the repository's environment. If you
    activate the environment instead (`.venv\Scripts\activate` on Windows,
    `source .venv/bin/activate` elsewhere), plain `zephyr ...` works too.

## Install a released wheel into your own environment

[Quick install](#quick-install) gives zephyr its own environment. To put it in one you
already have, with PyTorch:

```bash
uv pip install "zephyr[app,gpu] @ <url of the .whl from the release>" --torch-backend auto
```

The wheel holds the served app's front end, so no Node is needed. Use `ui` in place of
`app` for the desktop app (`zephyr gui`).

## Hardware

**GPU.** An epoch of 200 steps takes about a minute on a desktop GPU (an RTX 4060 Ti),
so a full run of 200 epochs takes a few hours. Early stopping often ends it sooner. On
CPU it takes about 1.7 s per step, roughly 19 hours for a full run. Without a GPU, give
`zephyr run` the flags `--device cpu --amp off --num-workers 0`.

**Disk.** The feature cache keeps each clip's cropped gray frames, one byte per pixel,
at `select_fs`. A 96 × 96 box at 60 Hz takes about **2 GB per hour of video**. The app
tells you how much space a step needs before it fills the cache. Once a clip is cached,
training and scoring no longer read its video.

**Memory.** Inference runs in overlapping windows, so clip length is not limited by GPU
memory.

## Next steps

- New to zephyr? Follow the [tutorial](tutorial/index.md).
- Bringing your own recordings? Read [Preparing your own data](guides/your-data.md)
  first.

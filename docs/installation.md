# Installation

Zephyr runs on Windows, macOS and Linux. Training wants a CUDA GPU. Everything else,
including the app, runs on any machine.

## Quick install

You need two things: `uv` and `ffmpeg`.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It fetches
   Python for you.
2. Install `ffmpeg` (see [Requirements](#requirements)).
3. Install zephyr's latest release, with the app:

    ```bash
    uv tool install --python 3.12 "zephyr-breathing[app,gpu]" --torch-backend auto
    ```

4. Start the app. It opens in your browser:

    ```bash
    zephyr app
    ```

zephyr is published on PyPI as `zephyr-breathing`; the command is `zephyr`. uv installs
it in an environment of its own and puts `zephyr` on your `PATH` (if it says that
folder is not on your `PATH`, run `uv tool update-shell` and open a new terminal).
`zephyr --version` prints the version installed.

`--torch-backend auto` picks the PyTorch build for your machine: CUDA where there is an
NVIDIA GPU, CPU elsewhere. uv marks the option as experimental; to choose yourself, give
`cpu` or a CUDA version such as `cu126` in place of `auto`. Installed this way, the
`gpu` and `cpu` extras only add PyTorch, and `--torch-backend` decides which build.
`--python 3.12` because the PyTorch zephyr uses has no build for Python 3.14 or newer;
3.11 and 3.13 work too.

| To | Run |
| --- | --- |
| update to the latest release | `uv tool install --python 3.12 "zephyr-breathing[app,gpu]" --torch-backend auto --upgrade` |
| install a given release | `uv tool install --python 3.12 "zephyr-breathing[app,gpu]==0.8.0" --torch-backend auto` |
| remove it | `uv tool uninstall zephyr-breathing` |

Update with `uv tool install ... --upgrade` rather than `uv tool upgrade`, which takes no
`--torch-backend` and would fetch PyTorch from PyPI (the CPU build, on Windows).

To run the app on another machine and use it from yours, see
[the app](reference/web-app.md).

## Requirements

- **[uv](https://docs.astral.sh/uv/)**. It installs Python (3.11 to 3.13) if you have
  none.
- **`ffmpeg` and `ffprobe`** on your `PATH`. Zephyr decodes video with them.
- **No display.** Training, prediction, scoring and the app (`zephyr app`, used from a
  browser) all run headless.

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

## Headless machines and clusters

Training, prediction and scoring need no app. Leave the `app` extra out:

```bash
uv tool install --python 3.12 "zephyr-breathing[gpu]" --torch-backend auto
```

## Into an environment you already have

[Quick install](#quick-install) gives zephyr its own environment. To put it in one you
already have (Python 3.11 to 3.13), with PyTorch:

```bash
uv pip install "zephyr-breathing[app,gpu]" --torch-backend auto
```

Leave `app` out on a headless machine that only trains or predicts.

In a uv project, `uv add "zephyr-breathing[app,gpu]"` adds it, but `uv add` and
`uv sync` take no `--torch-backend`, and zephyr's own choice of PyTorch index does not
come with it: PyTorch comes from PyPI (a CUDA build on Linux, the CPU build on Windows
and macOS) unless your project points `torch` at a PyTorch index, as
[uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) shows.

## From a clone

To work on zephyr itself, install it from a clone of the repository: see [Install from
a clone](https://github.com/AllenNeuralDynamics/zephyr#install-from-a-clone) in the
README.

| Extra | Adds | Needed for |
| --- | --- | --- |
| `app` | FastAPI and uvicorn | the app (`zephyr app`), used in a browser; needs no display |
| `gpu` | PyTorch (in a clone, built for CUDA 12.6) | training and prediction on an NVIDIA GPU |
| `cpu` | PyTorch (in a clone, the CPU build) | machines without a GPU (`gpu` and `cpu` exclude each other) |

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

<div align="center">

<img src="docs/assets/logo.svg" alt="Zephyr" width="96" />

# Zephyr

### Breathing from video.

**A network that reads a mouse's breathing, and each inhale, from a camera on its snout.**

[![CI](https://github.com/AllenNeuralDynamics/zephyr/actions/workflows/zephyr-cicd.yml/badge.svg?branch=main)](https://github.com/AllenNeuralDynamics/zephyr/actions/workflows/zephyr-cicd.yml)
[![Documentation](https://github.com/AllenNeuralDynamics/zephyr/actions/workflows/docs.yml/badge.svg)](https://allenneuraldynamics.github.io/zephyr/)
[![Release](https://img.shields.io/github/v/release/AllenNeuralDynamics/zephyr?style=flat-square&color=4f86e8)](https://github.com/AllenNeuralDynamics/zephyr/releases)
[![Python 3.11-3.13](https://img.shields.io/badge/python-3.11--3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://allenneuraldynamics.github.io/zephyr/installation/)
[![MIT license](https://img.shields.io/badge/license-MIT-f4c430?style=flat-square)](LICENSE)

**[Documentation](https://allenneuraldynamics.github.io/zephyr/) · [Tutorial](https://allenneuraldynamics.github.io/zephyr/tutorial/) · [Try it online](https://allenneuraldynamics.github.io/zephyr/app/)**

[Quick start](#quick-start) · [What it does](#what-it-does) · [How it works](#how-it-works) · [The app](#the-app) · [Your own data](#your-own-data) · [The paper](#the-paper) · [Documentation](#documentation)

<br />

<img src="docs/assets/demo.webp" alt="Three camera crops of a mouse's snout over scrolling breathing traces: the thermistor in white and Zephyr's predictions from the face, side and front cameras, with each predicted inhale marked" width="900" />

<sub>A mouse Zephyr never trained on: the crop each camera's network reads, the thermistor
(white) and the breathing each network predicts from video alone, with the inhales it
marks (dashed).</sub>

</div>

---

Zephyr learns breathing from recordings that have a breathing sensor (a nasal thermistor,
for example) beside the camera, then predicts it on videos that have none. It needs no
markers and no pose tracking: only a crop box around the snout. An app, used from a
browser on the machine with the videos or over SSH, walks a project from raw videos to a
trained, scored network and its predictions on new animals, and every step is also a
`zephyr` command you can script on a cluster.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (it fetches
Python) and [`ffmpeg`](https://allenneuraldynamics.github.io/zephyr/installation/#requirements)
(zephyr decodes video with it), then the latest release and its app:

```bash
uv tool install --python 3.12 "zephyr-breathing[app,gpu]" --torch-backend auto
zephyr app
```

zephyr is `zephyr-breathing` on PyPI; the command is `zephyr`. `--torch-backend auto`
picks the PyTorch build for your machine, CUDA or CPU (`cpu` or `cu126` to choose).
Update with the same install command and `--upgrade`, remove with
`uv tool uninstall zephyr-breathing`; leave `app` out on a headless machine.
[Installation](https://allenneuraldynamics.github.io/zephyr/installation/) has the
details: a given release, an existing environment, a cluster.

The app opens in your browser on a project folder and guides you through each step. The
[tutorial](https://allenneuraldynamics.github.io/zephyr/tutorial/) takes a folder of your
own recordings (per recording a video, its frame timestamps and a breathing sensor) from
videos to predictions.

No install? **[Try it online](https://allenneuraldynamics.github.io/zephyr/app/)**: choose
an MP4, place the crop box on the snout, and get the predicted breathing. The video never
leaves your computer; it is decoded and predicted on your own GPU in Chrome or Edge.

## What it does

- **One input: gray frames.** Each frame is cropped to a box around the snout and
  converted to gray. Zephyr needs no markers and no pose tracking.
- **Two outputs.** A continuous breathing trace, and an *onset head* that marks each
  inhale with a probability.
- **The view you have.** A network learns the camera view it is trained on, whatever
  your rig films: the face from the front, from the side or from below.
- **Quality control without a sensor** (experimental). Each prediction gets label-free
  scores, placed among the network's own validation windows.

## How it works

<div align="center">
<img src="docs/assets/architecture.svg" alt="The network: snout crops go through a per-frame CNN encoder, are resampled to a 60 Hz grid by frame timestamps, and are read by a dilated temporal network with a waveform head and an inhalation onset head" width="900" />
</div>

Frames are picked from the camera's own frames at `select_fs` (60 Hz by default), by
their timestamps. A **CNN** encodes each cropped gray frame into a vector. The vectors
are then resampled onto a fixed 60 Hz grid, again using the real frame timestamps, so
irregular frame intervals land at their true times. A **dilated temporal convolutional network**
(TCN) then reads the whole sequence. It is non-causal, because inference runs offline
on complete clips. Two heads read the TCN's output:

- the **signal head** predicts the z-scored breathing trace, trained with a
  correlation loss against the thermistor;
- the **onset head** predicts the probability of an inhale at each sample, trained
  against the inhale peaks a detector finds on the thermistor.

Inhales are read from the onset head, not from peaks on the trace, at a threshold each
network chooses on its own validation clips.

## The app

`zephyr app` (the `app` extra) has two paths. **Train**: list the videos, place the
crops, label the breathing, split the sessions, train and read the scores. **Measure**:
choose videos, place the snout crop, predict and review each trace with its quality
control.

| Step | In the app | Command |
| --- | --- | --- |
| List the videos and check their files | Train: Videos | `zephyr clips scan`, `zephyr clips check` |
| Place one crop box per recording | Train: Snout | `zephyr annotate --prepare`, `--auto` |
| Check the breathing events the network learns from | Train: Labels | `zephyr annotate events --auto` |
| Crop every clip into a feature cache | Train: Train | `zephyr preprocess` |
| Split sessions, train and score | Train: Split, Train | `zephyr run` |
| Read the scores and traces | Train: Results | `zephyr evaluate` |
| Predict and judge new videos | Measure | `zephyr predict`, `zephyr quality-control` |

Each screen has a guided tour of its controls (**Help › Tour of this screen**; `?` lists
its keys). The app only runs these commands, so anything done in it can be repeated from the
command line (its **Copy command** button gives the exact one). It runs on the machine
with the videos and the GPU; from your desktop, open it through `ssh -L`. See [The
served app](https://allenneuraldynamics.github.io/zephyr/reference/web-app/).

## Your own data

Zephyr trains on videos with frame timestamps and a breathing sensor recorded on the same
clock, and predicts on videos alone. [Preparing your own
data](https://allenneuraldynamics.github.io/zephyr/guides/your-data/) covers the files it
needs, how to name them, and how to split animals fairly;
[Designing experiments](https://allenneuraldynamics.github.io/zephyr/guides/experiments/)
covers splitting by animal, validation and early stopping, and several folds. `examples/` holds one clip list and one
experiment to start from.

## The paper

Read the manuscript at
**[allenneuraldynamics.github.io/zephyr-manuscript](https://allenneuraldynamics.github.io/zephyr-manuscript/)**.
The benchmarks on our dataset, and the methods Zephyr is compared against, live in the
paper's repository,
[zephyr-manuscript](https://github.com/AllenNeuralDynamics/zephyr-manuscript).

## Documentation

| | |
| --- | --- |
| [Installation](https://allenneuraldynamics.github.io/zephyr/installation/) | Requirements, CPU or GPU, updating, an existing environment |
| [Tutorial](https://allenneuraldynamics.github.io/zephyr/tutorial/) | From videos to predictions, in the app |
| [Guides](https://allenneuraldynamics.github.io/zephyr/guides/your-data/) | Your data, experiments, the command line, quality control, several machines |
| [Reference](https://allenneuraldynamics.github.io/zephyr/reference/commands/) | Commands, clip lists, experiments, output files, scoring |
| [`web/README.md`](web/README.md) | The browser app |

## Repository

This repository is the `zephyr` package (`src/zephyr/`, its tests in `tests/`), with
the served app's front end (`app/`), its documentation (`docs/`) and the browser app
(`web/`). `data/` (inputs) and `runs/` (outputs) live at its root and are ignored by
Git.

### Install from a clone

To work on zephyr itself. Besides uv and `ffmpeg`, the app's front end needs
[Node](https://nodejs.org) 22 or newer (a release already holds it):

```bash
git clone https://github.com/AllenNeuralDynamics/zephyr
cd zephyr
uv sync --locked --extra gpu --extra app    # or --extra cpu; no --extra app headless
cd app && npm ci && npm run build && cd ..   # the app's front end, once per change
uv run zephyr app
```

In a clone, `gpu` installs PyTorch built for CUDA 12.6 and `cpu` the CPU build (they
exclude each other). `uv run zephyr ...` runs a command in the clone's environment;
with that environment activated (`.venv\Scripts\activate` on Windows,
`source .venv/bin/activate` elsewhere), plain `zephyr ...` works too. The checks a
change runs are in [`AGENTS.md`](AGENTS.md).

## About

Zephyr is developed at the [Allen Institute for Neural
Dynamics](https://alleninstitute.org/division/neural-dynamics/) and released under the
[MIT license](LICENSE). Report problems and ask questions on [GitHub
issues](https://github.com/AllenNeuralDynamics/zephyr/issues).

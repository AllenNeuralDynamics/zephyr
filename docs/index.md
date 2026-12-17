---
hide:
  - navigation
---

<div class="zephyr-hero" markdown>

# Zephyr

<p class="lead">Breathing from video. Zephyr is a CNN + TCN network that predicts a mouse's
breathing trace, and each inhale, from a camera on its snout. It takes you from raw videos to a
trained, scored network and its predictions on new animals.</p>

[Get started](installation.md){ .md-button .md-button--primary }
[Tutorial](tutorial/index.md){ .md-button }
[GitHub](https://github.com/AllenNeuralDynamics/zephyr){ .md-button }

<figure class="zephyr-demo">
  <img src="assets/demo.webp"
       alt="Three camera crops of a mouse's snout over scrolling breathing traces: the thermistor and Zephyr's predictions from the face, side and front cameras">
  <figcaption>A mouse Zephyr never trained on: the crop each camera's network reads, the
  thermistor (white) and the breathing each network predicts from video alone, with the
  inhales it marks (dashed).</figcaption>
</figure>

</div>

## What it does

You train it on recordings that have a breathing sensor (a nasal thermistor, for
example) beside the camera. It then predicts breathing on videos that have no
sensor.

- **One input: gray frames.** Each frame is cropped to a box around the snout and
  converted to gray. Zephyr needs no markers and no pose tracking.
- **Two outputs.** A continuous breathing trace, and an *onset head* that marks each
  inhale with a probability.
- **The view you have.** A network learns the camera view it is trained on, whatever
  your rig films: the face from the front, from the side or from below.
- **Honest scores.** Video and sensor are aligned by their timestamps, never by sample
  index. A video on both sides of a fold is refused, and clips a network trained on can
  never be scored by mistake.
- **Quality control without a sensor** (experimental). Each prediction gets label-free
  scores, placed among the network's own validation windows.

<div class="grid cards" markdown>

-   :material-download:{ .lg .middle } **Install**

    ---

    `uv` (it fetches Python) and `ffmpeg`, then one `uv tool install`. CPU or CUDA.

    [:octicons-arrow-right-24: Installation](installation.md)

-   :material-school:{ .lg .middle } **Tutorial**

    ---

    From a folder of your own recordings to a trained network and its predictions, in
    the app.

    [:octicons-arrow-right-24: Start the tutorial](tutorial/index.md)

-   :material-folder-cog:{ .lg .middle } **Your own data**

    ---

    Which files zephyr needs, how to name them, and how to split animals fairly.

    [:octicons-arrow-right-24: Preparing your data](guides/your-data.md)

-   :material-console:{ .lg .middle } **Command line**

    ---

    The same steps as commands, for clusters and scripts.

    [:octicons-arrow-right-24: The command line](guides/command-line.md)

</div>

## How it works

<figure markdown>
  ![The network: snout crops go through a per-frame CNN encoder, are resampled to a 60 Hz grid by frame timestamps, and are read by a dilated temporal network with a waveform head and an inhalation onset head](assets/architecture.svg){ .architecture }
</figure>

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

## The workflow

`zephyr app` serves the app ([The served app](reference/web-app.md)); every step runs
a `zephyr` command, which you can also run yourself.

| Step | In the app | Command |
| --- | --- | --- |
| List the videos and check their files | Train › [Videos](tutorial/clips.md) | `zephyr clips scan`, `zephyr clips check` |
| Place one snout crop per recording | Train › [Snout](tutorial/boxes.md) | `zephyr annotate --prepare`, `--auto` |
| Check the breathing events the network learns from | Train › [Labels](tutorial/breathing.md) | `zephyr annotate events --auto` |
| Split sessions into an experiment | Train › [Split](tutorial/train.md) | an experiment file |
| Crop every clip into a feature cache, train and score | Train › [Train](tutorial/train.md#train) | `zephyr preprocess`, `zephyr run` |
| Read the scores and traces | Train › [Results](tutorial/results.md) | `zephyr evaluate` |
| Measure and review new videos | Measure › [Videos, Snout, Breathing](tutorial/predict.md) | `zephyr predict --quality-control` |

## About

Zephyr is developed at the [Allen Institute for Neural
Dynamics](https://alleninstitute.org/division/neural-dynamics/) and released under the
MIT license. Report problems and ask questions on [GitHub
issues](https://github.com/AllenNeuralDynamics/zephyr/issues).

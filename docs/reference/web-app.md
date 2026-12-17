# The served app

`zephyr app` serves a browser app from the machine that holds the videos and the GPU.
The browser only shows it: every step runs on that machine as a `zephyr` command. Use
it on the machine itself, or from your desktop over SSH. It needs the `app` extra
([Installation](../installation.md)); it is not [Try it online](../online.md), which
runs in your own browser with no server.

This page is the reference for launching and trusting it. How each screen works is in
the app itself: every screen has a guided tour (below), and the
[tutorial](../tutorial/index.md) walks the whole workflow.

## Launching

```bash
uv run zephyr app                          # choose or create a project in the browser
uv run zephyr app my-project/              # a project folder; a new one becomes a project
uv run zephyr app --no-browser --port 8123 # print the link only
```

| Flag | Meaning |
| --- | --- |
| `path` | a project folder. A folder that is not a project yet becomes one |
| `--host` | the address to listen on (default `127.0.0.1`, this machine only) |
| `--port` | the port (default 8000). A busy port is skipped: the next ten are tried |
| `--no-browser` | print the link, open nothing |

It prints one line, `zephyr app: http://127.0.0.1:8000/?token=<token>`, and opens it.
Stop it with ++ctrl+c++; a running step is stopped with it.

The token is made anew each time the app starts, and every request needs it, so only
someone with the link can use the app. With `--host` set to an address other than this
machine's, anyone who can reach that address and has the link can use it; prefer SSH.

## On another machine

Run the app where the videos are, and open it from your desktop through an SSH tunnel:

```bash
uv run zephyr app my-project/ --no-browser   # on the machine with the videos
ssh -L 8000:localhost:8000 <host>            # on your desktop
```

Then open the printed link on your desktop (forward the port the app took, if 8000 was
busy). The app keeps running when the tab closes, but stops with the shell it was
started from: start it inside `tmux` (or `screen`) to survive a dropped connection, or,
on Windows, in a Remote Desktop session you disconnect from.

## The two paths

| Path | Steps | What it does |
| --- | --- | --- |
| **Measure** | Videos, Snout, Breathing | measures breathing in your videos with a network you have: choose the videos and the network, place the snout crop, predict, and review each trace with its quality control |
| **Train** | Videos, Snout, Labels, Split, Train, Results | trains a network on recordings with a breathing sensor: make a clip list, place its crops, check its breathing labels, split its sessions, train, read the scores, and hand the network to Measure |

Both Videos steps also have **Add data**, to add one recording by picking its files
when no name pattern fits it ([One recording at a
time](../guides/your-data.md#one-recording-at-a-time)).

A step opens once what it needs exists. The status bar shows the running step and opens
its log, with **Copy command** (the same command for a terminal) and **Stop**. The API
the browser uses is typed in `app/src/lib/types.ts`.

## Quality control

On the Breathing step, **Quality** shows each video's quality-control scores beside the
network's own validation windows (from `qc-reference.json` beside its checkpoint), and
marks the windows that lie beyond the range of the well-predicted ones. It shows
scores, never a verdict: what to make of them is your call ([Quality
control](../guides/quality-control.md)). A network without a reference shows videos
against each other only.

## What it writes

| Where | What |
| --- | --- |
| `<name>.toml` at the project's root | a Train path's clip list, its crops and labels |
| `experiments/<name>.toml` | an experiment, written by Split; replaced only from its text editor, when you say so |
| `predictions/<set>/` | a Measure set: `videos.toml`, `crops.json`, and the predictions and reports `zephyr predict` writes |
| `frames/`, `cache/`, `runs/` | what the commands it runs write |
| your user settings | the recent projects and which tours you have seen (`%APPDATA%\zephyr\app.json` on Windows, `~/.config/zephyr/app.json` elsewhere), never in a project |

Every step runs a `zephyr` command on this machine, in a child process of the server,
with the arguments the command line takes (**Copy command** gives that line), so a crash
or **Cancel** leaves the app running. It never deletes a video, never writes a run
folder outside the project, and keeps its
activity log in memory only. It asks before it makes a folder a project, fills the
feature cache (saying how much space it takes), predicts or trains again over existing
outputs, scores a run again, replaces an experiment, writes an experiment with no
validation sessions (no calibration will be made), or saves a list changed on the
server since it was read. A set whose folder holds predictions from another network is
never replaced: give the new set another name, and the old predictions are kept.

## Tours and keys

The first time the app opens, a card offers a quick tour. After that, each screen's tour
starts the first time you open it; **Skip** turns that off. **Help › Tour of this
screen** replays the current one, **Help › Restart all tours** starts every screen's
tour again on its next visit, and **Help › Keyboard shortcuts** (or `?` on any screen,
not while typing) lists that screen's keys.

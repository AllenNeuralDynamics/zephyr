# The served app

`zephyr app` serves a browser app from the machine that holds the videos and the GPU.
The browser only shows it: every step runs on that machine as a `zephyr` command. Use
it on the machine itself, or from your desktop over SSH.

It has two paths. **Measure** measures breathing in your videos with a network you
already have: choose the videos, place the snout crop, predict, and review each trace
with its quality control. **Train** trains a network on your own recordings with a
breathing sensor: make a clip list, place its crops, label its breathing, split its
sessions, train, read the scores, and hand the network to Measure.

It needs the `app` extra ([Installation](../installation.md)). It is not
[Try it online](../online.md), which runs in your own browser with no server.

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
| `--port` | the port (default 8000). A busy port is skipped: the next ten are tried, and each one taken is named. With the default host a port must be free on both `127.0.0.1` and `::1`, so a tunnel to `localhost` reaches the app and no other program |
| `--no-browser` | print the link, open nothing |

It prints one line and opens it in your browser:

```text
zephyr app: http://127.0.0.1:8000/?token=<token>
```

Stop it with ++ctrl+c++. A running step is stopped with it, with every process it
started; an open page holds the stop for two seconds at most.

## The link

The token in the link is made anew each time the app starts. Every request to the
server needs it, so only someone with the link can use the app. The page keeps the
token for its tab and removes it from the address bar. A tab opened without it shows
"open the link `zephyr app` printed", and so does an open tab once the app has been
restarted (the new token is in the new link); a step it was following shows as stopped.

With `--host` set to an address other than this machine's, anyone who can reach that
address and has the link can use the app; the app says so when it starts. Prefer SSH.

## On another machine

Run the app where the videos are and open it from your desktop through an SSH tunnel.

On the machine with the videos:

```bash
uv run zephyr app my-project/ --no-browser
```

On your desktop:

```bash
ssh -L 8000:localhost:8000 <host>
```

Then open the printed link on your desktop. If the app took another port because 8000
was busy, forward that port instead.

The app keeps running when the tab closes; open the link again to see the step it is
on. It stops when the shell it was started from closes, so a dropped SSH connection
stops it too. To keep it running across one, start it inside `tmux` (or `screen`) on
Linux and macOS: `tmux new -s zephyr`, start the app, detach with ++ctrl+b++ ++d++,
and `tmux attach -t zephyr` later. On Windows, start it in a Remote Desktop session and
disconnect from the session instead of signing out, or run it under WSL in `tmux`.

## Measure breathing in your videos

The steps are listed on the left: **Videos**, **Snout** and **Breathing**. A done step
can be opened again. The status bar shows the running step, its progress, and a button
that opens its log, with **Copy command** and **Stop**. ++l++ opens and closes the log.

1. **Welcome.** Choose **Measure breathing in my videos**, then a project folder on
   the server, or a recent project. **New inference project…** asks, in turn, for the
   folder (and to make it a project), the network, and the videos, then opens Snout.
2. **Videos.** Choose a folder of videos on the server; the folder view shows only
   folders and videos. **Files** is the pattern of the videos' names (`*.mp4` again
   for each new folder), to take one camera's videos from a folder of several.
   **Timestamps** (beside it, `{stem}.parquet` by default) is each video's timestamps
   file in its folder, `{stem}` standing for the video's name; another pattern is
   given to `zephyr clips scan --timestamps`. The
   app lists the videos and how many have no timestamps file. When some have none, **Frames per second** is
   required: it is given to every video of the folder, and frame *i* is taken at
   *i* / rate seconds (this assumes no dropped frames). Choose the **Network**: a
   `best.pt` of the project's runs, or any `.pt` file on the server (shown by its last
   three folders, e.g. `all-cameras / cv_0 / seed-17`). **Use these N
   videos** makes a set (asking first above 50 videos): `zephyr clips scan
   --checkpoint`, then `zephyr annotate --prepare`.
3. **Snout.** Each video's frame, with the crop at the network's size. Click the snout
   to place the crop. The strip below has a dot per video: placed by you, placed
   automatically, or still to place. **Place the rest for me** places the unplaced
   crops where the ones you placed match their frame. **Predict breathing** runs
   `zephyr predict --quality-control`, keeping the cropped frames in the project's
   `cache/`. **Advanced**, beside it and closed until opened, sets the **Onset
   threshold** (`--head-threshold`, between 0 and 1; empty: the network's own) and the
   **Device** (`--device`: Auto, CPU or GPU). They last until the page is reloaded and
   are passed only when set. Predicting more videos into a set at another threshold
   than its earlier predictions is refused by `zephyr predict`: choose **Predict all
   again**. Quality control compares against the network's `qc-reference.json`,
   calibrated at one threshold: another threshold is refused at once, naming it (build
   the reference again with `zephyr quality-control` to use another). The quality-control window length has no `zephyr predict` flag, so it is
   not offered. **Settings** opens a side panel for the video on screen, or for all
   the videos selected on the Videos step when it is one of them: **Input scale**
   (the video is resized by it before the crop, so
   the crop covers less of a video above 1) and **Frame rate** (instead of its
   timestamps; **Use timestamps** takes it off). The crop size and the frame size are
   shown but not settable: the network was trained on them, and `zephyr predict`
   refuses a crop of another size. A video already predicted keeps its prediction
   until it is predicted again.
4. **Breathing.** One video at a time: the crop at the playhead, the breathing trace,
   the inhales marked along the top, and a bar of the whole video. **Quality** opens
   the quality-control panel. **Export** downloads the set's predictions and reports
   as a zip. **See output folder** lists the files of the set's folder on the server
   (below).

   The bar under the tracks is the overview: the whole video, with the visible window
   as a box. Drag across it to choose a window (it changes when you let go), drag the
   box to move it and its edges to resize it; a click elsewhere centres the window
   there. On the tracks, ++shift++ + drag shows the range dragged over. Beside the
   overview, the window's length in seconds: always the current one, it takes a length
   typed (++enter++; `90`, `2 min` and `1:30` all work), kept about the same centre
   and inside the video, or one of 1 s, 5 s, 10 s, 30 s, 1 min and All. Every track,
   the video and the crop follow the one window.

   The breathing trace is one line at every zoom: zoomed out it fills the range each
   pixel covers (a one-frame spike still shows), zoomed in it is the samples. The
   rate and the quality measure are drawn as bars, one per bin from its start to its
   end, as in the quality-control dashboard. The rate's bins are the breaths (inhale
   to inhale, at 1 / its length) when zoomed in, and fixed bins of 0.5 s to 1 min,
   each the mean rate of its breaths, when zoomed out; a pause over 2 s leaves a gap.
   The quality measure has a bar per quality-control window. Hover either to see the
   bin's span and value.

## The output folder

**See output folder** on the Breathing step lists what is in the set's folder,
`predictions/<name>/`, on the server: the `.prediction.parquet` files first, then the
quality-control reports, `predictions.json` and the set's lists, each with its size and
when it was written, and the video it belongs to. The folder's full path is above the
list, with **Copy**.

- It only lists: nothing is opened, moved or deleted, and the server may be another
  machine, so no file manager is opened. **Download zip** is **Export**'s zip.
- A video taken out of the set keeps its files in the folder; they are listed, marked
  **not in the set**.
- A set not predicted yet says so; predict it from Snout.

## A set's videos

The Videos step of a set shows its videos as **Thumbnails** or as a **List** (a row per
video: name, path, length, frames per second, timestamps, snout placed, predicted; a
long path is cut in the middle, its file name kept, and shown whole on hover). The
choice lasts until the page is reloaded.

- Click selects a video, Ctrl-click (Cmd-click) adds or takes one off, Shift-click
  selects a range, Ctrl+A selects them all and Escape none. Double-click or Enter
  opens a video.
- **Remove N videos** (or Delete) takes the selected videos out of the set's list in
  one change, after asking. No file is deleted from disk: the videos stay where they
  are, and their predictions and reports stay in the set's folder, no longer counted
  as the set's. A set keeps one video at least.

## Changing the network

The top bar shows the open set's network (its full path on hover); the set switcher
shows each set's. **Change network…** (there, or in **File**) makes a **new** set of the
same videos for another network: the open set, its crops, predictions and quality
reports are only read.

- Choose the network. The dialog then says the new set's name (`<set>-<network>`,
  which you can change; a name taken asks for another), how many videos it holds, and
  whether the crops come along.
- The crops (and each video's input scale) come along only when the new network works
  on the same frame size and crop size; otherwise the new set opens on Snout with
  nothing placed. Frame rates and timestamps always come along.
- Nothing is predicted until you ask. The project's feature cache is shared: a network
  with the same `[preprocess]` and crop reads the frames already cut, another one cuts
  its own (**Predict breathing** says how much space that takes).
- A file that is not a network gives `zephyr`'s own message, and no set is made.

## Editing a set's list

**Edit as text** on the Videos step of a set (or **File › Edit the set's list as
text…**) shows its `videos.toml` in the window: any field of the
[clip list](clip-lists.md) can be changed there, on the server, without a desktop
editor. The text is highlighted as TOML (tables, keys, strings, numbers, comments),
with line numbers; ++ctrl+s++ saves.

- **Save** first loads the text as every step loads a list. A list that does not load
  is not saved, and the loader's message shows under the text; when the message names
  a line (a TOML syntax error), that line is marked. A saved list replaces
  the old one at once (written beside it, then moved over it).
- When the file changed on the server since it was opened (a crop placed in another
  tab, an edit elsewhere), **Save** asks before overwriting it, or loads that version.
- **Reload** reads the list again; **Check files** runs `zephyr clips check` on the
  saved list, its output in the log.
- Unsaved text stays while you go to another step and back; closing the editor or the
  page with unsaved text asks first.
- Saving never predicts again and never deletes a file. A video added in the text gets
  its frame read (`zephyr annotate --prepare`), as **Add videos** does. A predicted
  video whose crop, frame, timestamps, frame rate or `[preprocess]` changed keeps its
  prediction; the status bar names it, to predict it again (**Predict all again**). A
  video taken out keeps its files, which no longer count as the set's.

## Quality control

The panel shows each video's quality-control scores beside the network's own
validation windows: those with a true F1 at or above the split you set (**Split at
true F1 ≥**, 0.9 by default; the arrow keys step it by 0.05) and those below. **Network calibration**, from the reference, plots the onset
head's predicted probability against how often an inhale was there, with its precision
and calibration error, and how many inhales it used. The header counts the video's windows that lie beyond the good
range (the 5–95% range of the well-predicted validation windows) of the chosen
**Measure** (the first until another is chosen, there or on the quality track), on its
worse side only: below it for a measure that scores higher when the prediction
is better, above it for one that scores lower. A window scoring better than the
reference is never counted. A thin strip along the bottom of the trace, and under the
bar of the whole video, marks the counted windows.

It shows scores, never a verdict. What to make of them is your call
([Quality control](../guides/quality-control.md)). A network without a reference
(`qc-reference.json` beside its checkpoint) shows videos against each other only.

## What the app writes

A set is a folder of the project, `predictions/<name>/`:

| File | Holds |
| --- | --- |
| `videos.toml` | the set's clip list: its videos and their crops |
| `crops.json` | the set's network, and which crops were placed automatically |
| `<stem>.prediction.parquet` | each video's prediction ([Output files](outputs.md)) |
| `<stem>.qc.json` | each video's quality-control report |
| `predictions.json` | what the predictions were made with |

- It writes only clip lists, `crops.json` and new experiments. **Change network…**
  writes a new set's folder only, never one that exists. The list editor writes
  the set's `videos.toml` only.
- Videos added to a set go into its `videos.toml` (a video without a timestamps file
  needs **Frames per second**, as when the set was made), and a frame of each into
  `frames/`. A video taken out of a set leaves the list only: its prediction and
  report stay in the folder, but no longer count as the set's or go into the export.
- One frame per video goes into the project's `frames/`, and the cropped frames into
  its `cache/`.
- It runs every step as a `zephyr` command in a child process on the server. A failed
  step opens its log.
- The activity log (what the app did, each command line it ran and what the commands
  printed) is kept in the server's memory, its last 5000 entries; nothing is written.
- The **Breathing** view plays the set's original video from the server, read as it
  plays. The video is placed on the trace by the frame numbers in the prediction and
  the frame count and duration in the video file, never by a frame rate. While it
  plays, the video is the clock: the playhead follows the frame on screen, so the
  trace stays in step even when a slow link makes the video wait. A fragmented MP4
  (as many recording programs write) is fetched a fragment at a time around the
  playhead, so a long recording opens in about a second over SSH instead of being
  read through first.
- A set's name is its folder's: letters, digits, `.`, `_` and `-`, starting and ending
  with a letter or digit, and not a name Windows keeps for a device (`con`, `nul`,
  `com1`…).
- Its own settings (the five most recent projects, and when each was opened, and which
  guided tours you have seen) live in your user settings (`%APPDATA%\zephyr\app.json`
  on Windows, `~/.config/zephyr/app.json` elsewhere), never in a project.

It asks before it:

- makes a folder a project;
- replaces a set of the same name;
- fills the feature cache, saying how much space it takes and how much the drive has;
- predicts a set that already has predictions: **Predict all again**, or **Only the new
  ones**;
- saves a list over one changed on the server since it was opened;
- makes a set for another network (**Change network…**), saying first what it holds;
- throws away unsaved edits to a list.

## Train a network on your setup

Welcome's **Train a network on my setup** opens a project's clip list (or starts a new
one) on the Train path. Its steps are listed on the left: **Videos**, **Snout**,
**Labels**, **Split**, **Train** and **Results**; a step opens once what it needs
exists (Snout a list, Labels a list with a sensor, Split crops and a sensor, Train an
experiment, Results a run). The small Measure / Train switch above the steps (also in
**View**) goes to the other path where it was left. The menu bar's picker is the
project's clip lists, with **New clip list…**. The routes are listed in `app/PLAN.md`
("The API contract").

- **Lists.** A Train list is a clip list at the project's root, `<name>.toml`, as
  `zephyr clips scan` writes it without a network. Its crop
  size and frame ("Downsample to": native, 1/2, 1/3, 1/4 or any size) are free, unlike
  a Measure set's, which the network fixes. Every crop change is saved to the list at
  once.
- **Videos**. With no list open it makes one from a folder: the list's name,
  which files (`*.mp4`), the frame (native, 1/2, 1/3, 1/4), the frames per second when
  a video has no timestamps file, and the name, timestamps and breathing-file patterns
  behind **Other file names**. Each video shows whether its breathing sensor file was
  found; a new list takes only videos with one (`clips scan` refuses the others), so
  narrow **Files** and add the rest after. When the names do not match the name
  pattern, **Other file names** opens: the pattern is a regular expression searched in
  each video's name whose `(?P<group>…)` is the session, and the timestamps and
  breathing-file templates use `{stem}` and the pattern's other groups. For files named
  `<subject>_<date>_<time>_span<n>_<camera>.mp4` beside
  `<subject>_<date>_<time>_span<n>_thermistor.parquet`, the pattern
  `(?P<group>\d+_[\d-]+_[\d-]+)_span(?P<part>\d+)_FaceCamera` and the breathing file
  `{group}_span{part}_thermistor.parquet` make each session a group of two parts. A
  video whose name does not match is counted as such only (its timestamps and sensor
  are looked for once it matches). Names are cut in the middle from where the list's
  names start to differ, so long shared starts (a subject, a date) do not hide what
  tells them apart. An open list shows its videos as thumbnails
  or a table (session, path, length, timestamps, sensor, crop). Select with click,
  ++shift++ / ++ctrl++ and ++ctrl+a++, **Remove** (or ++delete++) takes videos out of
  the list (their files stay), **Add videos** adds files from any folder, named by the
  list's own patterns (one without its breathing file goes in with `thermistor =
  false`). **Edit as text** opens the list in the TOML editor, saved through zephyr's
  loader as a Measure list is; **Check files** runs `zephyr clips check` and shows its
  result on each video, the refused ones and their problems in the side panel; videos
  added since are counted as not checked.
- **Snout**. Everything the Measure path's Snout does, plus what a list without
  a network may change: the crop size (− / + beside its size, or ++bracket-left++ /
  ++bracket-right++), **Frame** (Downsample to: width × height and Apply, or native /
  1/2 / 1/3 / 1/4), per video its parts (each part's own crop or the recording's),
  **Copy previous**, **Exclude**, and in **Settings** the input scale and frame rate of
  the video (or the videos selected on Videos). Changing the size or the frame once crops
  are placed says first what it invalidates (the cut frames, and the networks trained
  from the list) and asks, once per visit.
- **Labels**. The breathing label editor, in one window that does not
  scroll, with its three tabs. **Editor**: the list's videos (● unsaved, ✓ reviewed,
  the mark) and its events or spans (filters for inhale, exhale and violations; click
  an event to go to it; add, delete, or double-click a span's start or end to type
  it), the five counts, the mark, the window and the y limits of each track, then the
  raw trace with its inhale and exhale marks, the processed trace, the rate with the
  raw amplitude and the breaths out of band, and the overview. Spans are drawn on the
  traces: drag an edge to move it, right-click to delete it. On the right are the rate,
  inhale-to-exhale and exhale-to-inhale distributions (drag the band's edges; **Reset
  band to 2-15 Hz**) and the detector with each parameter's bounds. A parameter
  changed runs the detector on the video once typing pauses (one request at a time);
  **Apply to this clip** runs it at once. **Methods**: the detector for the picked
  videos or for all, the marks, Reviewed, clearing spans and removing videos, over a
  sortable table of every video's numbers and their mean (double-click a row to open
  it in the Editor; right-click for the marks). **Selection**: **Auto** (the default
  detector for all), the suggestions and their thresholds, **Apply suggestions to
  unreviewed videos**, the marks and clearing spans, over the scores per video. These
  are scores only, never a verdict. Bulk tools show their progress in the header and
  write a line to the log. Changes stay on the server until **Save** (++ctrl+s++),
  which writes the list, comments kept. Leaving the
  step with unsaved changes asks to save first.
- **Split**. An experiment is `experiments/<name>.toml`. The form makes a new
  one only: a name, seeds, the train / validation / test shares (validation sessions pick the best epoch and stop training early) with **Draw** (its
  number picks the same sessions again) or each session's side clicked by hand, epochs
  (1 to 10000), steps per epoch (1 to 100000), device, precision and data workers
  (0 to 64); **Write experiment** refuses a name that exists. The list beside it shows
  each experiment and what it has run; its text icon opens the experiment in the text
  editor (the same editor as a set's list), which checks it with zephyr's own loader
  first and is the only way to replace one, after saying how many runs were trained
  from it (they keep their own `config.json`).
- **Train**. Choose an experiment and see what runs (folds by seeds, epochs by
  steps, device, precision and what the cache still needs), then **Run**,
  **Smoke test**, **Preprocess** (cut the frames only) or **Resume** a stopped run.
  **Advanced** sets the validation snippets (clips by seconds) and a device or
  precision for this run only. Each is `zephyr run` in a child process, with its traces
  saved for Results. A run's progress is its `history.json`, sent to the browser as it
  grows: loss and whole-clip validation curves, the epoch, seconds per epoch, time
  trained and at most how long is left, and the validation snippets a run prints (never
  saved). Its runs (each fold and seed) are a list on the left; **Cancel** stops the
  job and **Log** shows what it printed. Reloading the page mid-run finds the run still
  going, with its curves so far: a page opened while a step runs opens on the step that
  follows it (Train for training and preprocessing, Results for scoring, Measure for
  predicting), not on Welcome.
- **Results**. Each run of the project (real runs, then smoke runs), or a run
  folder from elsewhere opened read only (**Open a run folder…**). Its scores by test
  group and by clip (sortable, with a clip's saved trace against its sensor), its
  training curves, and **Score** again: its test groups, or another list, as a job.
  Scores only, never a verdict. **Use this network** hands the run's `best.pt` to the
  Measure path: a new set of videos with it, or a new set of an existing set's videos
  (**Change network…**).

It asks before it:

- makes a list whose file exists (it never does: choose another name);
- saves labels or a list over a file changed on the server since it was read;
- replaces an existing experiment: only from the text editor, when you say so. Runs
  trained from it keep their own `config.json`;
- trains again where runs (or smoke runs) exist, which deletes them;
- resumes when that scores finished runs again, or scores a run again, replacing its
  scores;
- fills the feature cache, saying how much space it takes and how much the drive has.

It never trains into a folder outside the project's `runs/`.

## Tours and keys

The first time the app opens, a card offers a quick tour. **Take the tour** shows the
screen's main controls one at a time; after that each screen's tour starts the first
time you open it. **Skip** turns that off. In a tour, ++right++ / ++left++ (or **Next** /
**Back**) move, ++escape++ or **Skip tour** ends it; a control not on screen (an empty
project) is left out.

Replay them from **Help**: **Tour of this screen**, or **Restart all tours** (every
screen's tour starts again on its next visit). **Help > Keyboard shortcuts**, or `?` on
any screen (not while typing in a field), lists that screen's keys. Which tours you
have seen is kept in your user settings, so it survives a restart on another port.

## Snout keys

| Key | Does |
| --- | --- |
| click | place the crop, centred where you click |
| arrows | nudge by 1 pixel (++shift++: 10) |
| ++n++ / ++p++ | next / previous video |
| ++r++ | remove the crop |
| ++a++ | place the rest for me |

On the Train path's Snout also:

| Key | Does |
| --- | --- |
| ++bracket-left++ / ++bracket-right++ | smaller / larger crop (asks first once crops exist) |
| ++1++ / ++2++ / ++3++ | part 1, 2, 3 of the recording |
| ++o++ | this part's own crop, or the recording's |
| ++c++ | copy the previous video's crop |
| ++x++ | exclude the video, or include it again |

On the Train path's Videos: ++ctrl+a++ selects every video, ++escape++ none, ++delete++
removes the selected ones from the list (asking first).

## Breathing keys

| Key | Does |
| --- | --- |
| ++space++ | play / pause |
| ++n++ / ++p++ | next / previous video |
| ++q++ | open / close the quality panel |
| wheel | zoom about the cursor (++shift++ + wheel: pan) |
| drag | pan |
| ++shift++ + drag | show the range dragged over |
| ++escape++ | let go of that range |
| click | move the playhead |
| double-click | show the whole video |
| overview: drag across it | show the range dragged over |
| overview: drag the box, or its edges | move the window, or resize it |
| overview: ++left++ / ++right++ | move the window by a tenth of it (++shift++: by all of it) |
| overview: ++home++ / ++end++ | the window at the start / the end |
| overview: ++plus++ / ++minus++ | halve / double the window |

## Labels keys

| Key | Does |
| --- | --- |
| ++ctrl+s++ | save into the clip list |
| ++x++ | start an exclude span at the pointer; again to end it |
| ++i++ | the same for an include span |
| ++shift+x++, right-click | delete the span at the pointer |
| ++escape++ | drop the span started |
| ++ctrl+z++ | undo the last span change |
| ++ctrl+e++ | the next mark (unset, include, exclude) |
| ++ctrl+r++ | Reviewed on or off |
| ++ctrl+enter++ | apply the detector to this video |
| ++ctrl+alt+enter++ | apply it to the picked videos (Methods) |
| ++ctrl+shift+enter++ | apply it to every video in use |
| ++alt+1++ / ++2++ / ++3++ | Editor, Methods, Selection (++ctrl++ + digit where the browser leaves it) |
| ++ctrl+shift+a++ | add videos |
| ++delete++ | remove the video shown (Methods, Selection: the picked ones) |
| ++n++ / ++p++ | next / previous video |
| ++left++ / ++right++ | pan by half the window (++shift++: all of it) |
| ++up++ / ++down++ | zoom in / out |
| wheel, drag, ++shift++ + drag, double-click | as on the Breathing step |

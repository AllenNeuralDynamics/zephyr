# Zephyr app (browser front end, Python server): design record

`zephyr app` serves a browser app from the machine that holds the videos and the GPU.
It has two paths over one project: **Measure** (choose videos, place the snout crop,
predict, review the trace and its quality control) and **Train** (make a clip list,
place its crops, label its breathing, split its sessions, train, read the scores, and
hand the network to Measure). The user's guide is `docs/reference/web-app.md`.

**Architecture:** a small FastAPI server (`zephyr.app`) owns the project, runs every
step as a `zephyr` command in a child process (`app/command.py`'s `Job`), and serves
JSON, images, the original videos and decimated traces. A React single-page app
(`app/`) is built into the Python package and served by it. Nothing runs on the client
but the UI, so the app is used locally or through `ssh -L`.

**Tech stack:** Python 3.11+, FastAPI, uvicorn. React 19, TypeScript, Vite, Tailwind
v4, shadcn/ui (Radix), Zustand, lucide-react, uPlot, CodeMirror 6, vitest, MSW. Fonts
bundled with `@fontsource` (no CDN: the server may be offline).

**Design reference:** the app itself. The HTML mocks it was drawn from (`app/design/`)
were removed with the desktop app; the Labels step keeps everything visible at once.

## Decisions (do not reopen)

- React + shadcn/ui, dark only.
- One user per server instance. No accounts. The server binds `127.0.0.1` by default and
  every `/api` call needs the session token.
- Videos live on the server. The client never uploads video. It receives one still
  frame per video (for the crop), cropped frames from the feature cache (for review),
  decimated traces, and the original video read by range for playback.
- The network is a checkpoint file the user picks on the server (or a `best.pt` of the
  project's runs). No download list. No dataset paths or bucket names in `src/`.
- Quality control shows scores and where they sit among the checkpoint's validation
  windows. **It never shows a verdict** ("reliable", "pass", "fail"): that is zephyr's
  rule (`docs/guides/quality-control.md`, `app/quality.py`). In place of a verdict tag:
  the count of windows beyond the reference's good range, on the measure's worse side
  only (a window scoring better than the reference is not counted).
- The two paths share one project folder (below). A Measure set's crop size and frame
  are its network's; a Train list's crop size and "Downsample to" are free.
- An existing experiment is replaced only from the text editor, when the user says so
  (the user overrides the file themselves); a form never replaces one.
- A detector parameter changed in Labels runs at once on the video shown (once typing
  pauses), without a separate Apply step; **Apply to this clip** stays.
- Results ends with **Use this network**: `RunSummary.checkpoint` handed to the existing
  `POST /measure/sets` (New inference project) or `POST /measure/sets/{name}/copy`
  (Change network); no route of its own.

## Rules

- `AGENTS.md` in full. In particular: the app only runs commands in
  `app/worker.py`'s `COMMANDS`, in a local child process; it writes only clip lists, a
  set's `crops.json` and new experiments; it never silently re-predicts, re-scores,
  restarts, creates a project or fills the cache (the server answers `409` with a
  reason, the UI asks, then repeats the call with the confirming field); feature caches
  are read only through `zephyr.features`; clip paths go through `config.canonical`;
  never use a frame rate the user has not confirmed (one read from a video's metadata
  only prefills a field, marked as such).
- No Qt import anywhere under `zephyr/app/`.
- Python dependencies only in the `app` extra (`fastapi`, `uvicorn`). `zephyr app`
  without them exits with the install hint (`need_app`). Test-only: `httpx`, which
  FastAPI's `TestClient` needs, is in the root `dev` group.
- Checks: `uv run ruff format . && uv run ruff check . && uv run pytest -q` from the
  root; `npm run check && npm test && npm run build` in `app/`. All run in CI, and the
  wheel build runs `npm ci && npm run build` first so `static/` is in the wheel.
- UI copy: sentence case, plain words, no explanatory paragraphs on screens. One
  instruction and one primary button per screen. Detail goes in tooltips and panels
  that open on demand. The window never scrolls; only panel bodies do.

## Theme tokens (`src/index.css`)

`bg #0D0E10`, `panel #15171A`, `raise #1D2024`, `line #272B30`, `text #E9ECEF`,
`dim #8A9199`, `faint #5B626A`, `accent #6CC4FF` (text on accent `#07212F`),
`good #4CC98A`, `poor #F0706A`, `warn #F2B950`, `stage #08090A` (behind frames and
video). IBM Plex Sans 12.5px base; IBM Plex Mono with tabular numbers for values.
Radius 6px. Borders, not shadows. Menu bar 34px, status bar 24px, step rail 144px, side
panel 268px.

## Guarantees (each has a test)

1. A request without the token, or with a wrong one, gets `401` on every `/api` route,
   including images and the event streams.
2. `path` values that are relative, contain `..`, or name a set like `../x` are refused
   with `400`; set names match `^[A-Za-z0-9._-]{1,64}$`, start and end with a letter or
   digit, and are not a Windows device name.
3. A folder whose videos have no timestamps file and no frame rate given is refused
   with a message that names the videos; the rate is never guessed. The rate a
   video's metadata states (`GET …/recording`) only prefills Add data's field,
   marked "from the file"; nothing uses it until the user presses Add.
4. Predicting into a set that already has predictions answers `409` with
   `reason: "predictions_exist"`; keeping frames answers `409` with
   `reason: "cache_space"` and the bytes needed and free; nothing starts until the
   call is repeated with the confirming field.
5. A job that exits non-zero is reported `failed` with its log reachable, and the page
   that started it shows the last log lines.
6. A trace of any length returns at most `2 * px` points per series.

## Files

```text
packages/zephyr/src/zephyr/app/
  __init__.py     the CLI (`main`), `need_app`
  server.py       `create_app(state) -> FastAPI`: auth, static files, routers
  state.py        `AppState`: project, token, recent projects, tours (`TourSettings`), `JobManager`, `ActivityLog`
  command.py      `Job`: a `zephyr` command in a local child process
  worker.py       the child process (`python -m`), `COMMANDS`
  jobs.py         `JobManager`: chains of `Job`, log buffer, progress, events
  log.py          `ActivityLog`: the activity log
  files.py        the server folder listing, `checked_path`
  project.py      `Project`: a project folder, its lists, experiments, runs and steps
  measure.py      the Measure path: sets, frames, boxes, predict, traces, quality
  quality.py      `QualityState`: a predictions folder's quality control
  decimate.py     `envelope(t, y, t0, t1, px)`, `rate_bins` (numpy only)
  mp4.py          a fragmented MP4's pieces
  lists.py        the Train path's lists and their crops (`Lists`)
  labels.py       the label editor's routes (a `TuneState` per list)
  label_view.py   what the label editor draws
  train.py        split, experiments, runs, results
  static/         the built front end (gitignored; in the wheel)
packages/zephyr/tests/test_app_*.py, tests/_app.py (the `client` fixture)
app/              the React app (`app/README.md`)
```

`zephyr app [path] [--host 127.0.0.1] [--port 8000] [--no-browser]`: prints
`http://127.0.0.1:8000/?token=...` and opens it unless `--no-browser`. `path` is a
project folder (made a project when new). A busy port: try the next ten, say which was
taken. Recent projects persist in the user's config dir (`%APPDATA%\zephyr\app.json` on
Windows, `$XDG_CONFIG_HOME/zephyr/app.json` or `~/.config/zephyr/app.json` elsewhere),
never in a project.

## How the two paths share a project

One project folder. The Train path's **lists** are the clip lists at its root
(`<project>/<name>.toml`, `clips scan` without `--checkpoint`, so nothing is fixed by a
network); `experiments/<name>.toml`, `frames/`, `cache/` and
`runs/<experiment>/[smoke/]<fold>/seed-<n>/` are shared. The Measure path's sets are
`predictions/<set>/` (`videos.toml`, the app's own `crops.json`, the predictions and
reports). `ProjectInfo.checkpoints` holds every `best.pt` under `runs/`, so a run
trained here is a network the Measure path offers at once.

The Train routes live in three modules, all under `/api/train`, all behind the token:
`app/lists.py` (lists, their crops: Videos and Snout), `app/labels.py` (Labels),
`app/train.py` (Split, Train, Results). `Lists` (one `BoxState` per list, under a lock)
is shared by the three routers.

## Navigation and who owns what (front end)

The step rail shows the path the user is on (`pathOf(screen)`): Measure's three steps
(Videos, Snout, Breathing), or Train's six (`train-videos`, `train-snout`, `labels`,
`split`, `run`, `results`), with done, current and to-do marks; a done step is
clickable. No rail on Welcome. A quiet Measure / Train switch sits above the rail (and
in View); switching picks the other path up where it was left (Measure: `resumeStep`;
Train: the open list's first step not done). On the Train path the menu bar's set
picker becomes the clip-list picker (the open list, remembered per project; "New clip
list…"). A Train step opens once its input exists: Snout a list with clips, Labels one
with a sensor, Split crops and a sensor, Train an experiment
(`ProjectInfo.experiments`), Results a run (`GET /train/runs`, read on entering the
path).

The status bar shows the running job's label, a progress bar when it has one, and a
button opening the log drawer (the log, "Copy command" and "Stop"); right, a dot and
`session.host`. A failed job turns the label `poor` and opens the drawer.

**Tours.** Each screen has a guided tour (`src/tours/`: a list of stops, each a
`data-tour` anchor, a title and one to three sentences; a stop not on screen is
skipped): a dimmed page with a cut-out round the stop's element and a popover (Next,
Back, Skip tour; arrows, Escape). The first launch shows an offer card in a corner,
never a takeover: **Take the tour** starts this screen's and then each screen's on its
first visit, **Skip** turns that off. Help has **Tour of this screen**, **Restart all
tours** and **Keyboard shortcuts** (also `?`: the screen's keys, `src/tours/shortcuts.ts`).
What was seen is `TourSettings`, kept by the server in the user's `app.json` (the
browser's storage changes with the port).

`src/store.ts` holds the session, project, current set and step, and jobs. The Train
path has three areas, each in its own files: **lists** (Videos, Snout:
`lib/api/lists.ts`, `stores/lists.ts`, `components/train-lists/`), **labels**
(`lib/api/labels.ts`, `stores/labels.ts`, `components/labels/`) and **train** (Split,
Train, Results: `lib/api/train.ts`, `stores/train.ts`, `components/train/`), with the
screens in `screens/train/`. Navigation is `lib/trainNav.ts` and the shell. The mock
server (`src/mocks/`, MSW, `npm run dev:mock`) answers every route with contract-shaped
data.

## Screens

### Measure

- **Welcome.** "I want to…": **Measure breathing in my videos**, **New inference
  project…** (a folder, asked to be made a project, then **Which network?**, then the
  Videos step, which lands on Snout), **Train a network on my setup** (a project, then
  its list on Videos, or the new-list flow when it has none), **Resume a project** with
  up to five recent projects under it, and **Open a project…**. A `409 not_a_project`
  asks "Make this folder a zephyr project?" and repeats with `create: true`.
- **Videos.** The folder browser inline (folders and videos only, at most 300 rows then
  "and N more") and what `/measure/preview` found (count, how many lack a timestamps
  file). **Files** (`*.mp4` again for each new folder) and **Timestamps** beside it;
  when some videos lack one, **Frames per second** is required. A network row
  (`CheckpointPicker`). Above 50 videos, "Use all N videos?" is asked first. **Use these
  N videos** → `POST /measure/sets` (name: the folder's, made unique), follows the job,
  then goes to Snout; `409 set_exists` asks before replacing ("Its crops are replaced.
  Predictions already made are kept."). A set's Videos step shows its videos as
  **Thumbnails | List** (in memory; the list has a row per video: name, path cut in the
  middle with the full path on hover, length, fps, timestamps, snout, predicted),
  selects with click, Ctrl/Cmd-click, Shift-click, Ctrl+A and Escape, opens with
  double-click or Enter, and has **Remove N videos** (and Delete: asks first, says no
  file is deleted), **Add videos**, **Add data** (one video by its files: video,
  then its timestamps file or frame rate, the ones found next to it by the naming
  filled in and marked "found next to the video"; `AddData`) and **Edit as text**.
- **Snout.** The frame fills the canvas, the crop is drawn over it at the network's size
  (not resizable), a click places it (`PUT`, optimistic), the strip below shows every
  video with a dot (`good`: placed by you, `warn`: placed automatically, `faint`: to
  place). Keys: click, arrows nudge 1 px (Shift: 10), `N`/`P`, `R` remove, `A` auto.
  Primary: "Place the rest for me" while any is unplaced, then "Predict breathing",
  handling both `409`s ("Predict all again" / "Only the new ones"; "Keeping frames needs
  1.2 GB; 212 GB free. Continue?"). **Advanced** beside it (onset threshold, device), in
  memory only. **Settings**: a side panel with input scale and frame rate for the
  current video or the selection holding it, the crop and frame read-only.
- **Breathing.** One video at a time, without a verdict tag. Bar: previous, video name,
  next; "N of M windows beyond the good range" in `dim` when there is a reference
  (tooltip: the measure counted and its side); Quality (toggles the side panel); Export
  (`export.zip`); **See output folder** (`OutputsDialog`: the set's folder, read only).
  Body: the crop at the playhead (`CropView`, hidden on `404`), the original video
  (`Player`), and the tracks (`Tracks`: the trace, the network's inhales or the DSP peaks
  and troughs, the onset probability, the rate and the quality measure).
  - The trace is one stroked line through each bucket's min and max (`lib/trace.ts`
    `envelopePath`: the extreme nearer the point before first, so a slope is one line
    and a one-sample spike still shows; the samples when zoomed in), never two lines
    with a band between them. Windows `outside` are a 4px `poor` strip along the
    bottom edge.
  - The rate and quality tracks are square bins, as the QC dashboard's per-window
    strip: each bin (a `Trace.rate` bin, a `Windows` window) is a bar from its own start
    to its own end, up from the track's bottom to its value (`lib/bins.ts` `binRects`),
    so a missing one is a gap and overlapping ones overlap; quality bars beyond the good
    range are `poor` with the strip under them, the good range stays a faint band.
    Hovering either track names the bin's span and value (scores only).
  - Wheel zooms about the cursor, drag pans, Shift+drag draws a band and zooms to it on
    release (Escape lets it go; `components/trackPointer.ts`), double-click resets.
  - The whole-video bar under the tracks (`SeekBar`) is the overview: its envelope from
    the `OVERVIEW_PX` trace already fetched, the visible window as a box. Dragging across
    it sets the window once, on release; dragging the box moves the window and its edges
    (6 px) resize it, live; a click outside the box centres the window there. It is a
    focusable `slider` ("Visible window"): arrows move by a tenth (Shift: a whole
    window), Home/End, +/− halve and double. Beside it, **Window length in seconds**
    (`WindowSize`): shows the length on every view change, Enter applies a typed length
    about the centre, clamped (`trace.spanView`), with presets 1 s, 5 s, 10 s, 30 s,
    1 min, All.
  - All of it moves the one `TraceModel` view, so `/trace` is asked for the visible span
    once the view settles (80 ms debounce, stale replies dropped), never per mouse move,
    and the last data stays on screen meanwhile. Play advances the playhead with the
    video and scrolls the view. The client seeks the video with
    `currentTime = frame / frames * duration` (`Clock`); it never reads a rate from the
    stream.
  - `QualityPanel` (side panel): the count line; "Against videos with a known answer":
    legend, then `MeasureRows` for the first three measures and "All N measures" to
    expand; each row three boxes (5–95% whisker, 25–75% box, median tick) for `good`,
    `poor` and this video, with the video's median as a number. A **Measure** picker
    (shared with the quality track). A "Split at true F1 ≥" field (default from
    `good_f1`, the arrow keys step it by 0.05) refetches. "Network calibration":
    `ReliabilityPlot` (predicted against observed, diagonal, dot area by `n`) with
    precision and ECE raw → fitted. Without a reference: one line, "This network has no
    reference; videos are shown against each other."
- **Change network…** (top bar, beside the open set's network, and File): states the
  new set's name (`<set>-<network>`, editable, checked), how many videos, and whether
  the crops come along, then lands on Snout. The set switcher shows each set's network.

### Train

- **Videos** (Train): a folder, its files' naming (`[derive]`: pattern, timestamps,
  thermistor), preview (session and sensor per video), the frame ("Downsample to":
  native, 1/2, 1/3, 1/4 or W×H), a name; makes the list and caches one frame each. An
  open list: its videos as thumbnails or a table, Remove, Add videos, Add data (one
  recording by its files, for names no pattern fits: video, session, sensor file,
  timestamps file or frame rate; `AddData`), Edit as text, Check files (each clip's result read from the job's log).
- **Snout** (Train): the Measure Snout screen on a `BoxSet`, with -/+ (8 px), the frame
  choices, exclude, copy previous, own crop per part, input scale and frame rate per
  video. Changing the crop size or frame once crops are placed says what it undoes and
  asks once a visit (the server takes the change at once).
- **Labels**: option B. Left: videos with marks and filters; centre: raw, processed,
  rate+amplitude and overview tracks with spans and markers; right: Events/Spans tabs,
  counts, three distributions with the band, the detector and its parameters, marks,
  previous/next; Methods and Selection tabs for the bulk tools; Save.
  Single-key shortcuts never fire while a field is focused (`isTyping`); the way out
  is the field's: Enter commits, Escape reverts, both blur it (`leaveField`), and a
  press on the trace or overview blurs it too (its blur commits).
- **Split**: the list's sessions into train / stop-early / test (percentages and draw,
  or by hand), seeds, epochs, steps per epoch, device, precision, data workers, a
  name; Write experiment. **Edit as text** opens the experiment in the text editor.
- **Train**: the experiment, Smoke test / Run / Preprocess / Resume, snippets on/off
  (clips × seconds), each ask answered in place; the running run's curves (train/val
  loss, xcorr, F1s) from its history stream, the snippet gallery, the job log, Cancel.
- **Results**: runs (real, then smoke) or a run folder opened from elsewhere (read
  only), per run its scores by group and by clip, the curves, a clip's saved trace
  against its sensor, Score its test groups / Score on another list, **Use this
  network**.

### The text editor

`ListEditor` takes a `source` (load, save, the reasons it handles, an optional
`replace` ask), so the same component edits a set's list, a Train list and an
experiment. The text is CodeMirror 6 (`components/TomlEditor.tsx`,
`@codemirror/legacy-modes`' TOML mode, the theme tokens, IBM Plex Mono, line numbers),
loaded with `React.lazy` so it is a chunk of its own. Save, Reload and Check files (on
the saved list, disabled while there are unsaved edits); the loader's message under it,
and when the message names a line (tomllib's `(at line N, column M)`, tomlkit's `at line
N col M`) that line is marked; a message naming none marks none. Unsaved text is kept in
memory across steps and asked about before it is dropped or the page closed.

---

## The API contract

All routes are under `/api`, JSON unless noted. Auth: `Authorization: Bearer <token>`,
or `?token=<token>` (needed for `<img>`, `<video>` and `EventSource`). Errors are
`{"detail": str, "reason"?: str, ...}` with a 4xx status. Paths in JSON are absolute
strings on the server, with forward slashes. A malformed body or query (a missing
field, a wrong type, a value out of its bounds) is `400` with a string `detail`, as
every other error. `app/src/lib/types.ts` holds these types verbatim.

```ts
type Session = {
  version: string; host: string;           // zephyr version, server hostname
  cuda: boolean; device: string | null;    // torch.cuda; device name
  ffmpeg: boolean;                          // ffmpeg and ffprobe found
  project: ProjectInfo | null;
  recent: Recent[];                         // at most 5, newest first
};
type Recent = { path: string; name: string; opened: string | null };  // ISO time last opened
type TourSettings = {                         // the guided tours, in the user's config file
  offered: boolean;                              // the first-launch offer was answered
  auto: boolean;                                 // a screen's tour starts on its first visit
  seen: string[];                                // tours finished or skipped, by screen
};
type LogEntry = {
  seq: number; time: string;                       // ISO, server clock
  source: "app" | "command" | "output";            // what the app did | a command line it ran | a command's own output
  level: "info" | "warning" | "error";
  text: string; job: string | null;
};
type ProjectInfo = {
  root: string; name: string;
  checkpoints: { path: string; label: string }[];   // the project's best.pt files
  sets: SetSummary[];                                // predictions/<name>/videos.toml
  lists: ListSummary[];                              // the Train path's clip lists: <root>/*.toml
  experiments: string[];                             // experiments/*.toml, by stem
};
type SetSummary = { name: string; videos: number; placed: number; predicted: number;
  checkpoint: string | null };                       // the set's network: crops.json, else predictions.json, else the list's note
type CopyPlan = {                                    // what a copy of a set for another network holds
  videos: number; placed: number;
  carry: boolean;                                    // the crops come along: same frame and crop size
  why: string | null;                                // why they do not
  frame: [[number, number], [number, number]];       // the set's frame, the network's
  crop: [number | null, number];                     // the set's crop (null: none placed), the network's
};
type CopyMade = CopyPlan & { name: string; carried: boolean; job: Job | null };
type FileEntry = { name: string; path: string; kind: "dir" | "video" | "checkpoint" | "file"; size: number | null };
type RecordingFiles = { frame_rate: number | null; timestamps: string | null; thermistor: string | null };   // GET …/recording: what Add data prefills on picking a video: the rate its metadata states (for the user to check), the files next to it by the naming (null: none)
type Listing = { path: string; parent: string | null; entries: FileEntry[];
                 roots: string[] };          // each drive on Windows ("C:/", "D:/"), else ["/"]
type Job = {                               // a chain of commands run in order; one chain runs at a time
  id: string; command: string; command_line: string; label: string;  // command: the running (or stopping) step; command_line: every step, joined with " && "
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number | null;                 // 0..1 when the command prints one
  returncode: number | null;
};
type VideoRow = {
  key: string;            // the recording's key in BoxState, URL-safe (see Measure details)
  stem: string; video: string;
  placed: boolean; by: "user" | "auto" | null; score: number | null;
  box: [number, number, number, number] | null;   // x, y, w, h on the list's frame
  predicted: boolean; has_qc: boolean;
  timestamps: boolean | null;       // its timestamps file is there; null: it is on `frame_rate` instead
  frame_rate: number | null;        // the clip's frame_rate (in place of timestamps), if any
  duration: number | null;          // seconds, from its timestamps' (or prediction's) file footer; null when not known without reading the video
  frame: [number, number] | null;   // its own frame (input scale other than 1), which `box` is on; null: the list's
  input_scale: number;              // its frame over the list's (1: the list's)
};
type MeasureSet = {
  name: string; checkpoint: string; frame: [number, number]; box_size: number;
  videos: VideoRow[];
};
type Trace = {
  origin: number; duration: number;        // seconds; times below are relative to origin
  t: number[]; lo: number[]; hi: number[]; // signal envelope per bucket
  onset: number[];                         // max onset probability per bucket
  inhales: number[]; threshold: number | null;
  peaks: number[]; troughs: number[];      // DSP peaks and troughs of the trace, [] when not available
  rate: { start: number[]; end: number[]; hz: number[] };  // breathing rate from the network's inhales as bins, at most px (see Measure details)
};
type Clock = {            // maps trace time to the original video, without any frame rate
  duration: number;       // the container's duration, seconds
  frames: number;         // the container's frame count
  t: number[]; frame: number[];   // at most 2000 points of (trace time, frame index) from the prediction's `frame` column
};
type Fragments = {       // a fragmented MP4's pieces, which the client fetches itself (Media Source Extensions)
  mime: string;                 // 'video/mp4; codecs="avc1.64002a"'
  init: [number, number];       // byte range [start, end) of ftyp + moov
  fragments: [number, number, number][];   // [decode time in seconds, start byte, end byte) per moof + mdat, in file order
};
type Quality = {
  has_reference: boolean; split: boolean; good_f1: number;
  measures: { name: string; label: string;          // SHOWN first
              better: "higher" | "lower" | null }[];  // which way a better prediction scores (MEASURES); null: a description
  rows: Record<string, QRow[]>;                      // by measure name
  calibration: null | { precision: number; ece_raw: number; ece: number; events: number;
                        reliability: { predicted: number; observed: number; n: number }[] };
};
type QRow = { label: string; kind: "good" | "poor" | "video"; stem: string | null;
              spread: [number, number, number, number, number] | null; n: number };
type Windows = { good_range: [number, number] | null;   // start, end: seconds from the trace's origin
                 windows: { start: number; end: number; value: number | null; percentile: number | null; outside: boolean }[] };
type Outside = { good_range: [number, number] | null;
                 counts: Record<string, number> };   // by stem: windows beyond the good range (as Windows' `outside`); a video without windows is absent
type ListText = { text: string;      // a set's predictions/<name>/videos.toml
                  version: string };  // SHA-256 of the file's bytes, named again when saving
type ListSaved = ListText & {
  outdated: string[];    // stems predicted already whose clip the saved list predicts otherwise (their files are kept)
  job: Job | null;       // `annotate --prepare` when a video of the list has no cached frame yet
};
type OutputFile = {
  name: string;
  kind: "prediction" | "report" | "settings" | "list" | "other";  // .prediction.parquet | .qc.json, .qc.parquet | predictions.json | videos.toml, crops.json, .clip.toml | anything else
  size: number;            // bytes
  modified: string;        // ISO, server clock
  stem: string | null;     // the video it belongs to, when its name says so
  listed: boolean | null;  // that video is in the set's list; null: no video, or the list does not load
};
type Outputs = { folder: string;      // the set's folder on the server
                 files: OutputFile[] };  // files only, no subfolder: predictions, reports, settings, lists, other; each by name

// Shapes the route tables give inline.
type LogChunk = { lines: string[]; next: number };
type LogPage = { entries: LogEntry[]; next: number };
type PreviewVideo = { path: string; name: string; has_timestamps: boolean };
type Preview = { videos: PreviewVideo[] };
type JobStarted = { job: Job };
type ApiErrorBody = { detail: string; reason?: string; [key: string]: unknown };
type LabelsCleared = Labels & { cleared: number };       // POST …/labels/spans/clear
type LabelsChanged = Labels & { changed: number };       // POST …/labels/suggestions/apply
type LabelsAdded = Labels & { added_now: number };       // POST …/labels/videos
type LabelsSaved = Labels & { saved: number };           // POST …/labels/save: videos with a detector of their own
type Snippets = { snippets: Snippet[] };                 // GET /jobs/{id}/snippets
type CacheSpaceAsk = { need_bytes: number; free_bytes: number; todo: number; cached: number; unknown: number };  // 409 cache_space
type CacheNeed = CacheSpaceAsk;                         // GET /train/experiments/{name}/cache
type RunsExistAsk = { smoke: boolean; runs: { label: string; status: string }[] };   // 409 runs_exist
type RescoreAsk = { runs?: string[]; file?: string };   // 409 rescore: resume (run labels) / evaluate (the scores file)
type ExperimentExistsAsk = { runs?: number };           // 409 experiment_exists: from the text editor, runs trained from it
type NoValidationAsk = Record<string, never>;         // 409 no_validation: Write experiment with no validation sessions (no calibration) until confirm_no_validation

// The Train path: lists and crops.
type StepState = { state: "todo" | "partly" | "done"; detail: string };
type ListSummary = {
  name: string; path: string;            // <project>/<name>.toml
  clips: number; sensed: number; boxed: number; groups: number;   // clips in use; with a sensor; with a crop; sessions
  error: string | null;                  // it does not load (or its name is not one the app uses)
  steps: { clips: StepState; boxes: StepState; labels: StepState };   // Project.list_steps
};
type FrameChoice = { label: string; divisor: number; size: [number, number] | null };
type TrainPreview = {
  videos: { path: string; name: string; group: string | null; has_timestamps: boolean; has_sensor: boolean }[];
  groups: number; native: [number, number] | null;   // the first video's size
  frames: FrameChoice[];                              // native, 1/2, 1/3, 1/4
};
type TrainVideoRow = {                   // one recording (its clips are its parts)
  key: string; stem: string; label: string; group: string; video: string;
  sensor: boolean;                       // it has a sensor file
  placed: boolean; by: "user" | "auto" | null; score: number | null;
  box: [number, number, number, number] | null;
  excluded: boolean;                     // marked exclude (Snout's X): not in use
  timestamps: boolean | null; frame_rate: number | null; duration: number | null;
  frame: [number, number] | null; input_scale: number;   // as VideoRow
  parts: { stem: string; video: string; own: boolean;    // own: a crop of its own
           box: [number, number, number, number] | null; frame: [number, number] }[];
};
type BoxSet = {
  name: string; frame: [number, number]; native: [number, number];
  box_size: number; step: number; min_box: number;       // 8, 16
  divisors: FrameChoice[];
  placed: number; total: number;                          // recordings in use
  missing: string[];                                      // videos without a cached frame
  videos: TrainVideoRow[];
};
type GroupsInfo = { list: string; groups: { name: string; clips: number; sensed: number; excluded: number }[] };

// Labels. Times are seconds from the clip's first sensor sample (`origin`).
type Detector = { method: string; params: Record<string, number> };
type DetectorSchema = { name: string; doc: string;
  params: { name: string; default: number; gt: number | null; ge: number | null; lt: number | null; le: number | null }[] };
type ThresholdSchema = { name: string; label: string; default: number };
type Selection = "include" | "exclude" | null;
type LabelVideo = {
  key: string; name: string; stem: string; group: string;
  video: string | null; thermistor: string;
  method: string; changed: string;       // its detector; changed: its parameters off the method's defaults ("prominence_frac=0.3"; "": none)
  custom: boolean;                       // it has a detector of its own
  selection: Selection; reviewed: boolean;
  dirty: boolean;                        // changed since the last save
  spans: { exclude: number; include: number };   // counts
};
type Work = { text: string; done: number; total: number };
type Labels = {
  name: string; path: string;
  modified: boolean;                     // unsaved changes
  stale: boolean;                        // the list changed on disk since read (Save asks)
  list_events: Detector | null;          // the list's [events]
  pending_events: boolean;               // Auto set a new [events], written on Save
  default_detector: Detector;            // what Auto gives (clips scan's)
  band: [number, number];                // 2-15 Hz: "Reset band"
  added: number; removed: number;        // videos added / removed, unsaved
  detectors: DetectorSchema[]; thresholds: ThresholdSchema[];
  videos: LabelVideo[]; work: Work | null;
};
type Spans = { exclude: [number, number][]; include: [number, number][] };
type LabelAnalysis = {
  key: string; origin: number; band: [number, number];
  counts: { inhales: number; exhales: number; breaths: number; mean_rate: number | null;
            outside: number; ii_breaks: number; ee_breaks: number };   // the five counts and more
  rate_hist: { edges: number[]; inside: number[]; outside: number[]; mean: number | null };
  ie_hist: { edges: number[]; counts: number[]; median: number | null };
  ei_hist: { edges: number[]; counts: number[]; median: number | null };
  events: { t: number[]; kind: ("inhale" | "exhale")[]; rate: (number | null)[]; flagged: boolean[] };
  spans: Spans;
  detector: Detector & { custom: boolean; changed: string };
  selection: Selection; reviewed: boolean; dirty: boolean; can_undo: boolean; modified: boolean;
  took_ms?: number;                      // PUT .../detector only: the recompute's time
};
type Envelope = { t: number[]; lo: number[]; hi: number[] };
type Marks = { t: number[]; raw: number[]; proc: number[] };
type LabelTrace = {
  key: string; origin: number; duration: number; fs: number;
  raw: Envelope; proc: Envelope;                         // at most px buckets each
  rate: { t: number[]; hz: number[]; binned: boolean; width: number };   // binned: bin means at centres; else a step from each breath
  amplitude: { t: number[]; v: number[] };
  rate_flags: { t: number[]; hz: number[] };             // breaths outside the band
  flagged: { t: number[]; proc: number[] };              // their inhales on the processed trace
  markers: boolean;                                      // the span is at most 60 s
  inhale: Marks | null; exhale: Marks | null;            // null when !markers
  spans: Spans;
};
type LabelMetrics = { metrics: string[]; rows: ({ key: string } & Record<string, number | null>)[];
                      mean: Record<string, number | null>; used: number; excluded: number; took_s: number };
type Suggestions = {
  rows: { key: string; current: Selection; reviewed: boolean; suggested: "include" | "exclude";
          snr_db: number | null; consistency_z: number | null; good_frac: number | null;
          artifacts: number; accepted_s: number | null; include_spans: number; reason: string }[];
  snr_threshold: number | null; include: number; exclude: number; took_s?: number };

// Split, Train, Results
type Split = { train: string[]; val: string[]; test: string[]; name: string };
type ExperimentSummary = {
  name: string; path: string; error: string | null;
  folds: { name: string; train: string[]; val: string[] | null; val_fraction: number | null;
           test: Record<string, string[]>; epochs: number; steps_per_epoch: number }[];
  seeds: number[]; lists: string[]; output_dir: string | null;
  inside: boolean;                       // its runs land under the project's runs/
  runs: { real: number; smoke: number; trained: number; scored: number };
  machine: { device: string | null; amp: string | null; num_workers: number | null } | null;
};
type ExperimentText = { text: string; version: string };
type ExperimentSaved = ExperimentText & { experiment: ExperimentSummary };
type RunSummary = {
  id: string; label: string; path: string;
  experiment: string | null; fold: string | null; seed: number | null;   // null: no experiment of the project names it
  smoke: boolean; inside: boolean;
  status: string;                        // app.project.run_status: "12 of 40 epochs, best.pt from epoch 9, not scored" ("" before its first epoch)
  epochs: number; planned: number | null; best_epoch: number | null; seconds_per_epoch: number | null;
  trained: boolean; finished: boolean; stopped: boolean; queued: boolean; running: boolean;
  checkpoint: string | null;             // best.pt: what "Use this network" hands to Measure
  scores: string[];                      // "test" (evaluation.json) and each scores/<list>.json
  modified: string | null;               // null while queued: no folder yet
};
type HistoryRow = { epoch: number; train_loss?: number | null; val_loss?: number | null; xcorr?: number | null;
                    inhale_f1?: number | null; exhale_f1?: number | null; ema_xcorr?: number | null;
                    since_best?: number | null; seconds?: number | null; [key: string]: number | boolean | null | undefined };
type History = { rows: HistoryRow[]; next: number };
type RunStarted = { job: Job; runs: string[] };   // the run ids it trains
type RunScores = {
  source: string; file: string; head_threshold: number | null;
  measures: { name: string; label: string }[];
  groups: { name: string; recordings: number; summary: Record<string, number | null> }[];
  clips: { group: string | null; clip_id: string | null; values: Record<string, number | null> }[];
  summary: Record<string, number | null>;
};
type ScoredTrace = { clip: string; origin: number; duration: number;
  prediction: Envelope; truth: Envelope | null; onset: { t: number[]; hi: number[] } | null;
  threshold: number | null; inhale: number[]; truth_inhale: number[] | null };
type Snippet = { epoch: number; clips: { clip_id: string; time: number[]; truth: number[]; signal: number[];
  onset: number[]; truth_inhale: number[]; inhale: number[]; scores: Record<string, number> }[] };
```

### Session, files, projects, jobs, log

| Route | Does |
| --- | --- |
| `GET /session` | `Session` |
| `GET /files?path=` | `Listing` of a server folder; no `path`: the user's home. Hidden entries skipped; dirs first, natural order. `video`: `.mp4 .avi .mov .mkv`; `checkpoint`: `.pt` |
| `POST /project/open {path, create?}` | `ProjectInfo`. Not a project and no `create: true`: `409 reason: "not_a_project"` |
| `GET /settings/tours` | `TourSettings`: under `"tours"` in the user's config file (the recent projects' `app.json`); missing or unreadable: the defaults (`offered: false, auto: true, seen: []`) |
| `PUT /settings/tours` (a `TourSettings`) | keep it there, every other key of the file as it was; `TourSettings`. A `seen` entry not a tour name (`^[a-z0-9][a-z0-9-]{0,39}$`, at most 100): `400` |
| `GET /jobs` | `Job[]`, newest first |
| `GET /jobs/{id}/log?start=0` | `{lines: string[], next: number}`. A job keeps its first 2000 lines and its last 20000; `start` and `next` count every line logged, dropped ones included, and a `start` before a dropped stretch gets one `… N lines dropped …` line in its place (the events replay the same kept log) |
| `GET /jobs/{id}/events` | `text/event-stream`: `event: log` (`{line}`), `event: progress` (`{progress}`), `event: state` (`Job`), `event: snippets` (a run's validation snippets); on connect it first replays the log so far as `log` events, then the current `state`; closes after the final state (at once for a job already ended) |
| `POST /jobs/{id}/cancel` | `Job` |
| `GET /jobs/{id}/snippets` | `{snippets: Snippet[]}`: the last 50 a run printed (never saved); live as `event: snippets` on `/jobs/{id}/events` |
| `GET /log?after=<seq>` | `{entries: LogEntry[], next: number}`: the kept entries with `seq > after`, oldest first; `next` is the newest `seq` logged (the next `after`). The server keeps the last 5000. Without `after` (or `after=0`), and with an `after` beyond `next` (a restarted server), every kept entry: the history the app reads when it opens |
| `GET /log/events?after=` | `text/event-stream`, `event: entry` with a `LogEntry` (its `id:` is the `seq`); only what comes next unless `after` (or `Last-Event-ID` on a reconnect) asks for the kept entries after it first |

The log records, as `app`: a project opened or made, a set made or replaced (how many
videos, how many with timestamps), videos added or removed, a crop placed or removed,
what Auto placed and its lowest match, a prediction asked for and what the user
confirmed, a job queued, started, finished (with its duration) or failed (as `error`,
ending with the command's last output line: what went wrong), and any `5xx` the server
answered. As `command`: each command line as it starts. As `output`: each line a
command prints (`warning` when the line says so). The Train routes log each crop change
and bulk step.

### Measure

| Route | Does |
| --- | --- |
| `POST /measure/preview {folder, glob?, timestamps?}` | `{videos: {path, name, has_timestamps}[]}`; `glob` defaults to `*.mp4`; `timestamps` (default `{stem}.parquet`, `Derive().timestamps`) decides `has_timestamps`. A template outside the video's folder (absolute, `..`, starting `-`) or over fields other than `{stem}`/`{group}` is `400` |
| `POST /measure/sets {name, folder, glob?, timestamps?, checkpoint, frame_rate?, replace?}` | starts `clips scan --checkpoint` then `annotate --prepare`; `{job: Job}`. A `timestamps` other than the default is passed as `clips scan --timestamps` unless `frame_rate` is given (then every video is on the rate). Exists and no `replace: true`: `409 reason: "set_exists"`. Its folder holds predictions of another checkpoint (`predictions.json`'s SHA-256 is not the new checkpoint's), replace or not: `409 reason: "other_checkpoint"` with `checkpoint` (the one recorded), nothing written or started; never with a confirming field (the predictions are kept): the set takes a new name |
| `GET /measure/sets/{name}` | `MeasureSet` |
| `GET /measure/sets/{name}/frames/{key}.png` | the recording's cached frame at the list's frame size, PNG |
| `PUT /measure/sets/{name}/boxes/{key} {cx, cy}` | place the crop centred there (frame pixels), save the list; `VideoRow` |
| `DELETE /measure/sets/{name}/boxes/{key}` | remove the crop, save; `VideoRow` |
| `POST /measure/sets/{name}/boxes/auto` | match the unplaced from the placed (`BoxState.auto`), save; `MeasureSet` |
| `POST /measure/sets/{name}/predict {quality?, keep_frames?, restart?, confirm_cache?, head_threshold?, device?}` | `{job: Job}`. `quality` and `keep_frames` default true. See guarantee 4 for the `409`s; `restart` is `true` (all again), `false` (only new) or absent. `head_threshold` in (0, 1) is `--head-threshold`, `device` (`cpu`, `mps`, `cuda`, `cuda:N`) is `--device`, each only when given; with quality control, a `head_threshold` other than the one the checkpoint's `qc-reference.json` was calibrated at is `400 reason: "threshold_not_calibrated"` with `calibrated_at` (what `predict` refuses after loading the network). The quality-control window (`QualityParams.window_s`) has no `predict` flag and is not offered |
| `GET /measure/sets/{name}/videos/{stem}/trace?t0=&t1=&px=` | `Trace` for that span (default: all), `px` buckets (default 1200) |
| `GET /measure/sets/{name}/videos/{stem}/crop?t=` | the cropped gray frame nearest `t` (seconds from origin) from the feature cache, PNG; `404` when not cached |
| `GET /measure/sets/{name}/videos/{stem}/media` | the original video file, with HTTP `Range` support, for a `<video>` element |
| `GET /measure/sets/{name}/videos/{stem}/clock` | `Clock`; `404` before the video is predicted |
| `GET /measure/sets/{name}/videos/{stem}/fragments` | `Fragments \| null`: a fragmented MP4 of one H.264 track lists its pieces, which the client fetches from `/media` by `Range` and feeds to Media Source Extensions (a `<video>` reading such a file itself reads every `moof` first: minutes through a tunnel); `null` for any other video, which the browser reads whole |
| `GET /measure/sets/{name}/quality?good_f1=` | `Quality`; `404` when the set has no reports |
| `GET /measure/sets/{name}/videos/{stem}/windows?measure=&good_f1=` | `Windows`; `outside` is true when the value lies beyond `good_range` on the measure's worse side: below it for `better: "higher"`, above it for `"lower"`, never for `null` |
| `GET /measure/sets/{name}/outside?measure=&good_f1=` | `Outside`: every video's count of windows beyond the good range in one request, for the Breathing list (a request per video floods a tunnel on a large set); the server reads the set's reports once and keeps them while none changes |
| `GET /measure/sets/{name}/export.zip` | the set's `*.prediction.parquet` and `*.qc.json`, zipped |
| `GET /measure/sets/{name}/outputs` | `Outputs`: the set's folder (`predictions/<name>/`, found by the set's name, never a client path), its files only (hidden ones and subfolders skipped). Read-only: nothing is moved, deleted or sent; the files themselves download only through `export.zip`. A file of a video taken out of the list stays, `listed: false` |
| `POST /measure/sets/{name}/videos {paths, frame_rate?}` | add videos to the set's list (`clips.update_clip_list`), then `annotate --prepare`; `{job: Job}` |
| `GET /measure/sets/{name}/recording?path=` | `RecordingFiles` of the video *path*, what Add data prefills on picking it: `frame_rate`, the rate its first stream states (ffprobe's `avg_frame_rate`, else `r_frame_rate`; `null` when it states none or is not a video), marked "from the file — check it"; `timestamps`, the first that is a file of: the set's `[derive]` templates when its pattern matches the video's stem (`config.resolve_clip`), the defaults' (`{stem}.parquet`), then `{stem}.csv`; `thermistor: null`. Nothing found: `null`, never a guess. No file: `404`; no set: `404` |
| `POST /measure/sets/{name}/clip {video, timestamps? \| frame_rate?}` | Add data: one video by its files, whatever its name, then `annotate --prepare`; `{job}` (label `Reading the videos added to <name>`). One `[[clip]]` with `video`, `group` (its stem), `thermistor = false` and `timestamps` (parquet or CSV, column `Time`) or `frame_rate`, written into a copy of the list that replaces it only once it loads (`clips.add_clip`). In the set already (`config.canonical`): `400 listed`; neither or both of `timestamps` and `frame_rate`: `400` (`no_timestamps` when neither); a table without its columns: `400 bad_table`; a file that is not there: `404`; nothing written |
| `POST /measure/sets/{name}/videos/remove {keys}` | `MeasureSet`. Takes the videos out of the list in one write (`update_clip_list(remove=…)`), and their marks out of `crops.json`. Unknown key: `404`; every video: `400` (a list keeps one clip). Files (videos, predictions, reports) are kept |
| `DELETE /measure/sets/{name}/videos/{key}` | the same for one video; `MeasureSet` |
| `POST /measure/sets/{name}/videos/settings {keys, input_scale?, frame_rate?}` | `MeasureSet`. `input_scale` (0.05–16) gives each video a frame of its own (the crop keeps its pixel size); `frame_rate` (> 0) is written as the clips' `frame_rate`, `null` takes it off (timestamps again). Neither given: `400`. The crop size and the list's frame are not settable |
| `GET /measure/sets/{name}/list` | `ListText` |
| `PUT /measure/sets/{name}/list {text, version, overwrite?}` | `ListSaved`. The text is written beside the list and loaded as `Project.load_list` loads it (and resolved); one that does not load is `400 reason: "invalid_list"` with the loader's message and nothing replaced. A list whose bytes are no longer `version` is `409 reason: "list_changed"` with the current `version` unless `overwrite: true`. Then it replaces the list atomically. Nothing is predicted again or deleted |
| `POST /measure/sets/{name}/check` | `zephyr clips check <list>` as a job; `{job: Job}`. Label: `Checking the files of <name>` |
| `POST /measure/sets/{name}/copy/plan {checkpoint}` | `CopyPlan`; nothing written. A file that is not a network to predict with: `400 reason: "bad_checkpoint"` with the message `clips scan --checkpoint` would give |
| `POST /measure/sets/{name}/copy {checkpoint, name}` | `CopyMade`. Writes `predictions/<name>/videos.toml` (the set's list with the network's `[preprocess]` and note; boxes and frames of their own kept only when `carry`; frame rates, timestamps and every other field kept) and its `crops.json`, after loading the new list. A `<name>` folder that exists: `409 reason: "set_exists"`; a bad checkpoint: `400 bad_checkpoint`, nothing written. The set copied is only read. `job` is `annotate --prepare` when a video has no cached frame (frames are the project's, so usually none). Nothing is predicted |

Measure details:

- A set is `predictions/<name>/videos.toml`; `predict --out` is its folder.
- `/measure/*` without an open project: `400 reason: "no_project"`. `px` is 1..20000,
  `good_f1` 0..1.
- `key`: `BoxState` keys are recording ids that may hold `/`, `#` and `:`. The API key
  is the URL-safe base64 of that id without padding, decoded on the way in. A `stem`
  with `:` is refused.
- `by` and `score`: a crop placed through `PUT` is `"user"`; one placed by `auto` is
  `"auto"` with its score until that crop is moved or removed. This is kept in
  `predictions/<name>/crops.json` (the app's own file, not a clip list field), with the
  set's checkpoint; a crop present in the list but absent from that file (moved in
  another program) is `"user"`. Boxes are edited in process under one lock per set;
  every change saves the list.
- `POST /measure/sets` without timestamps and `frame_rate`: `400 reason: "no_timestamps"`
  with `videos: string[]` (the file names). `frame_rate` applies to every video of the
  folder (as `clips scan --frame-rate`). Job label: `Reading the videos of <name>`. It
  writes `crops.json` (the set's checkpoint, Auto's crops) at once; a replaced set
  starts with every crop unplaced.
- A set whose list cannot be opened for its crops (frames not cached yet, checkpoint
  gone, list not on the checkpoint's frame): `400 reason: "not_prepared"`; a set that
  does not say its checkpoint: `400 reason: "no_checkpoint"`.
- `POST .../predict` with a video unplaced: `400 reason: "unplaced"` with `videos`.
  `409 predictions_exist` carries `count`; `409 cache_space` carries `need_bytes`,
  `free_bytes`, `todo`, `cached`, `unknown` (as `app.project.CacheNeed`). Both, and
  `export.zip`, cover only the videos in the set's current list. Job label: `Predicting
  breathing in <name>`.
- `POST .../boxes/auto` with nothing placed by hand: `400`.
- A video taken out of a set no longer counts in `/quality` or `/outside`, though its
  `.prediction.parquet` / `.qc.json` stay in the set's folder.
- `Trace`: `t`, `lo`, `hi`, `onset` hold at most `px` points
  (`decimate.envelope(t, y, t0, t1, px)`: `px` equal-width buckets over `[t0, t1]`, min
  and max per bucket, empty buckets dropped); with no more samples than `px` in the span
  they are the samples (`lo == hi`). `onset` is `[]` for a network without an onset
  head. A non-finite value is `null`.
- `Trace.rate` (`decimate.rate_bins`): bins with their own `start` and `end`. A breath
  runs from one inhale onset to the next at `1 / its length`; one over 2 s is a pause
  and has no bin (a gap). While 16 of the span's `px` buckets are under 0.5 s every
  breath touching the span is its own bin; wider, the bins are the widest of 0.5, 1,
  2, 5, 10, 15, 30, 60 s that fits in 16 buckets, on multiples of it from 0 (still
  while panning), each the mean rate of the breaths whose middle falls in it (as the
  QC dashboard's rolling mean, which follows the zoom the same way). At most `px`.
- `crop` is `404` until the video is predicted with `keep_frames` and its crop is the
  one it was predicted with (a crop moved since misses the cache).
- Calibration comes from the reference's JSON (`onset_calibration`), `null` without it.
- The feature cache needs nothing for a copy: its entries are keyed by video,
  timestamps, recipe and box, so a copy for a network of the same `[preprocess]` and
  crop reads the old set's entries, and another recipe or crop writes its own (the
  predict `cache_space` ask says how much).

### Train: lists and crops (`/api/train`, `app/lists.py`)

| Route | Does |
| --- | --- |
| `POST /train/preview {folder, glob?, pattern?, timestamps?, thermistor?}` | `TrainPreview`; a pattern that does not compile: `400 bad_naming` |
| `POST /train/lists {name, folder, glob?, pattern?, timestamps?, thermistor?, divisor? \| target_size?, frame_rate?}` | `{job}`: `clips scan` (no `--checkpoint`) then `annotate --prepare`, label `Reading the videos of <name>`. A name that is not 1-64 of `[A-Za-z0-9._-]`: `400`; names not matching the pattern: `400 bad_naming` with `videos`; a video without its breathing file (`clips scan` refuses it: make the list without it, then add it): `400 no_sensor` with `videos`; no timestamps and no `frame_rate`: `400 no_timestamps` with `videos`; `<name>.toml` exists: `409 list_exists` |
| `GET /train/lists/{name}/list`, `PUT … {text, version, overwrite?}` | `ListText` / `ListSaved`, as a set's list: `400 invalid_list`, `409 list_changed` with `version`; `outdated` is always `[]` (nothing is predicted) |
| `POST /train/lists/{name}/check` | `{job}`: `clips check` (the Videos step reads each clip's result from the job's log: `ok `/`BAD` lines, then `- <problem>` lines) |
| `POST /train/lists/{name}/videos {paths, frame_rate?}` | Add videos: `{job}` (`annotate --prepare`, label `Reading the videos added to <name>`). Named by the list's `[derive]`; one without its breathing file goes in `thermistor = false`. All listed already: `400`; names not matching the pattern: `400 bad_naming` with `videos`; no timestamps and no `frame_rate`: `400 no_timestamps` with `videos` (a rate given is every new video's) |
| `GET /train/lists/{name}/recording?path=` | as a set's (above), by the list's `[derive]`, with `thermistor`: the first that is a file of the list's sensor template, then the defaults' (`thermistor_{group}_part_{part}.parquet`), each only when its pattern matches; a list that does not load: the defaults only |
| `POST /train/lists/{name}/clip {video, group?, thermistor?, timestamps? \| frame_rate?}` | Add data: one recording by its files, for names no pattern fits; as a set's (above), with its session `group` (blank: the video's stem; an existing one keeps it with that session's recordings) and its breathing sensor `thermistor` (parquet or CSV, `Time` and `Signal`; none: `thermistor = false`, as Add videos writes a video without one) |
| `POST /train/lists/{name}/videos/remove {keys}` | Remove (every part of each recording; the files stay): `BoxSet`. Every recording: `400`; an unknown key: `404` |
| `GET /train/lists/{name}/groups` | `GroupsInfo`: the sessions in use, in file order |
| `GET /train/lists/{name}/boxes` | `BoxSet`; frames not cached: `400 not_prepared` (then `POST …/frames/prepare`) |
| `POST /train/lists/{name}/frames/prepare` | `{job}`: `annotate --prepare` |
| `GET /train/lists/{name}/frames/{key}.png?part=` | that part's cached frame at its frame size |
| `PUT /train/lists/{name}/boxes/{key} {cx, cy, part?}` | place (click), save; `BoxSet` |
| `DELETE /train/lists/{name}/boxes/{key}?part=` | remove (`R`), save; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/exclude {value}` | `X`; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/copy-previous` | `C`; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/own {value, part}` | `O`: that part's own crop; `BoxSet` |
| `POST /train/lists/{name}/boxes/auto` | `A`; none placed by hand: `400`; `BoxSet` |
| `POST /train/lists/{name}/boxes/size {box_size \| delta}` | `[ ]`, -/+: every crop, clamped to 16..the frame; `BoxSet` |
| `POST /train/lists/{name}/boxes/target {size \| divisor}` | "Downsample to": the list's frame, crops rescaled from where they were put (a frame smaller than the crop size cuts it to fit; a larger one again gives the size back, and a crop pushed in from an edge returns: kept by this server's session, not in the list); `BoxSet` |
| `POST /train/lists/{name}/videos/settings {keys, input_scale?, frame_rate?, part?}` | as Measure's; `BoxSet` |

Every crop change saves the list at once and logs a line.

### Train: labels (`/api/train/lists/{name}/labels`, `app/labels.py`)

The draft (a `TuneState`) lives on the server until Save. All but `trace` answer with
`Labels` or `LabelAnalysis` so the client never computes events. Band:
`?band_lo=&band_hi=` (2, 15).

| Route | Does (control or key) |
| --- | --- |
| `GET …/labels` | `Labels`; a list without a sensor: `400 no_sensor`; not loading: `400 invalid_list` |
| `GET …/labels/work` | `Work \| null`: a bulk step's progress (polled while one runs) |
| `GET …/labels/videos/{key}/trace?t0&t1&px&band_lo&band_hi` | `LabelTrace` for the span (default all) |
| `GET …/labels/videos/{key}/analysis?band_lo&band_hi` | `LabelAnalysis` |
| `PUT …/labels/videos/{key}/detector {method, params}` | Apply to this clip (`Ctrl+Return`): `LabelAnalysis` with `took_ms`; `400 bad_params` |
| `POST …/labels/detector {method, params, keys? \| all?}` | Apply to selected (`Ctrl+Alt+Return`) / all (`Ctrl+Shift+Return`); `Labels` |
| `POST …/labels/auto` | Auto: the default detector for all, `[events]` set on Save; `Labels` |
| `POST …/labels/marks {keys, selection?, reviewed?}` | Unset/Include/Exclude (`Ctrl+E` cycles), Reviewed (`Ctrl+R`), Mark selected …; all excluded: `400`; `Labels` |
| `POST …/labels/videos/{key}/spans {kind?, start, end}` | `X`…`X` / `I`…`I`, Add exclude / include span; `LabelAnalysis` |
| `PUT …/labels/videos/{key}/spans/{kind}/{index} {start, end}` | double-click to type start/end; `LabelAnalysis` |
| `POST …/labels/videos/{key}/spans/remove {at, kind?} \| {spans: [{kind, index}]}` | `Shift+X` / right-click at a time; Delete selected; `LabelAnalysis` |
| `POST …/labels/videos/{key}/spans/undo` | `Ctrl+Z`; `LabelAnalysis` |
| `POST …/labels/spans/clear {keys} \| {unreviewed: true}` | Clear spans of selected / of all unreviewed (the client asks first: unsaved, in memory); `Labels & {cleared}` |
| `GET …/labels/metrics` | the Methods table's METRICS per video and their mean; `LabelMetrics` |
| `POST …/labels/suggestions {thresholds}` | Run suggestions (the nine thresholds, defaults for those left out); `Suggestions` |
| `GET …/labels/suggestions` | the last ones; none yet (or videos changed since): `404 no_suggestions` |
| `POST …/labels/suggestions/apply` | Apply suggestions to unreviewed; every clip out: `400`; `Labels & {changed}` |
| `POST …/labels/videos {paths}` | File, Add videos (`Ctrl+Shift+A`; paths through `checked_path`); `Labels & {added_now}` |
| `POST …/labels/videos/remove {keys}` | Remove (`Del`); `Labels` |
| `POST …/labels/save {overwrite?}` | Save (`Ctrl+S`): exactly `TuneState.save` (`update_clip_list` in place: comments kept, validated first). The list changed on disk since read: `409 list_changed`; `Labels & {saved}` |
| `POST …/labels/reload` | drop the unsaved changes; `Labels` |

Keys with no route are the client's: wheel / Shift+wheel / drag (zoom, pan), arrows
(pan, Shift a window), up/down (zoom ×1.5), `N`/`P` (next/previous video), `Ctrl+1/2/3`
(tabs), the y limits and Window (s), Reset band (`band_lo=2&band_hi=15`). File, Open
(`Ctrl+O`) is the Train path's list switcher.

### Train: split, runs, results (`/api/train`, `app/train.py`)

| Route | Does |
| --- | --- |
| `POST /train/split {list, shares?, draw?}` | `Split` (Auto split, `app.project.split_groups`): nothing written; too few sessions: `400` |
| `GET /train/experiments` | `ExperimentSummary[]` |
| `POST /train/experiments {name, list, train, val?, test, seeds?, epochs?, steps_per_epoch?, device?, amp?, num_workers?, confirm_no_validation?}` | Write experiment (`Project.new_experiment`, validated first); `test` is a list (one group "test") or `{name: groups}`; epochs and steps only when not `TrainParams`' defaults. With `val` sessions it also writes `head_thresholds` 0.20 to 0.85 (step 0.05): training settles `best.pt`'s onset threshold on them and writes its quality-control reference. Exists: `409 experiment_exists`; no `val`: `409 no_validation` (no calibration) until `confirm_no_validation`; does not validate (a clip without a crop, an unknown group…): `400 invalid_experiment`, nothing written |
| `GET /train/experiments/{name}/cache` | `CacheNeed` (what `409 cache_space` carries): what preprocessing its lists would add, shown before anything is asked; nothing written |
| `GET /train/experiments/{name}/text` | `ExperimentText` |
| `PUT /train/experiments/{name}/text {text, version, overwrite?, replace?}` | `ExperimentSaved`. Checked in this order: does not load: `400 invalid_experiment`; changed on disk since read (`version`): `409 experiment_changed` with `version`; exists and no `replace`: `409 experiment_exists` with `runs` (how many were trained from it: they keep their `config.json`). `version: null` makes a new one |
| `POST /train/preprocess {experiment \| list, confirm_cache?}` | `{job}`: `preprocess`; `409 cache_space` (`need_bytes`, `free_bytes`, `todo`, `cached`, `unknown`) unless confirmed |
| `POST /train/runs {experiment, mode, snippets?, device?, amp?, restart?, rescore?, confirm_cache?}` | `RunStarted`. `mode`: `smoke` (`run --smoke --restart`), `run` (`run --restart`), `resume` (`run --resume`); always `--save-traces`. `snippets` (`{clips: 4, seconds: 20}`, `null` for none). Asks: runs (or smoke runs) there for smoke/run: `409 runs_exist` (`smoke`, `runs: {label, status}[]`) until `restart`; finished runs for resume: `409 rescore` (`runs`) until `rescore`; `409 cache_space` until `confirm_cache` (preprocess then chained first). Runs outside `runs/`: `400 runs_outside` |
| `GET /train/runs?experiment=` | `RunSummary[]`, real runs first; queued ones of jobs started here included |
| `GET /train/runs/{id}` | `RunSummary`; a run a job of this server is about to train answers (and streams) before its folder exists. `id` is the folder's path, URL-safe base64 without padding (as a video's key): Results opens a run folder from elsewhere by its path, read only (`evaluate` answers `400 runs_outside`) |
| `GET /train/runs/{id}/history?after=` | `History` (non-finite as null) |
| `GET /train/runs/{id}/events?after=` | `text/event-stream`: `history` (`History`, rows since) and `status` (`RunSummary` without `modified`, when it changes), every second; never ends by itself, ends when the server stops |
| `GET /train/runs/{id}/scores/{source}` | `RunScores`: `test` or a list's stem; `404` without |
| `GET /train/runs/{id}/trace?clip&px&t0&t1` | `ScoredTrace` (saved `traces/`); `404` without |
| `POST /train/runs/{id}/evaluate {list?, rescore?, confirm_cache?, device?}` | `{job}`. No `list`: its test groups (`run --evaluate-only --folds --seeds [--smoke] --save-traces`); a `list`: `evaluate --checkpoint best.pt --clips --out scores/<list>.json`. Asks: the file exists: `409 rescore` with `file`; `409 cache_space`. `400 runs_outside`, `no_checkpoint`, `not_an_experiment_run` |

Cancel is `POST /jobs/{id}/cancel`; a run's snippets are `GET /jobs/{id}/snippets`.

### Asks

Every ask-first reason is a `409` with `reason`; the UI asks with the numbers it
carries and repeats the call with the confirming field: `not_a_project` (`create`),
`set_exists` (`replace`; for a copy: another name), `other_checkpoint` (another name only:
the other network's predictions are never deleted), `predictions_exist` (`restart`),
`cache_space` (`confirm_cache`), `list_exists` (rename), `list_changed` (`overwrite`),
`experiment_exists` (rename, or `replace` from the text editor), `no_validation`
(`confirm_no_validation`), `experiment_changed`
(`overwrite`), `runs_exist` (`restart`), `rescore` (`rescore`).

---

## Measured on real data

A GPU workstation, through an SSH tunnel; 12 five-minute 240 Hz face clips of 6
sessions, 360×270, 96 px crops: the list made and a frame of each read in 11 s; Labels'
first load 0.6 s; `PUT …/detector` 115-200 ms on the server, 0.6-0.7 s from the
keystroke (250 ms of it the typing pause); a span 0.35-0.45 s, undo 0.2 s; zoom, pan and
the overview at 56-57 frames per second; suggestions for 12 clips a few seconds; Save
under 1 s. Preprocess 795k frames in 2.5 min (about 5,300 frames/s, 1.8 GB); smoke test
77 s; 100 steps an epoch 36-47 s with validation each epoch; `predict --quality-control`
of 2 clips 38 s with their frames cut.

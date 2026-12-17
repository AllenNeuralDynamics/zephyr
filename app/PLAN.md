# Zephyr app (browser front end, Python server): design and implementation plan

> **For agentic workers:** implement task by task. Each task lists its files, the
> interfaces it consumes and produces, and the tests that prove it. Read `AGENTS.md`
> first; every rule there applies. Steps use `- [ ]` for tracking.

> **Note (the Qt app is gone):** `zephyr gui` and `zephyr.gui` were removed once this app
> replaced them; what this plan says of them is history. The headless modules it reuses
> now live in `zephyr.app`: `gui/project.py` → `app/project.py`, `gui/jobs.py` →
> `app/command.py`, `gui/worker.py` → `app/worker.py` (`COMMANDS`), `gui/quality.py` →
> `app/quality.py`, `gui/labels.py` → `app/label_view.py`. `gui/boxes.py`'s window is
> `zephyr/crop_window.py` (only `predict --box-gui`); the other `gui/` pages are deleted.
> The `ui` extra serves only that window; the `app` extra is unchanged.

**Goal:** a new `zephyr app` command that serves a browser app from the machine that
holds the videos and the GPU, with the "Measure breathing in my videos" path working end
to end: choose videos, place the snout crop, predict, review the trace and its quality
control.

**Architecture:** a small FastAPI server (`zephyr.app`) owns the project, runs every
step as a `zephyr` command in a child process (the existing `zephyr.gui.jobs.Job`), and
serves JSON, images and decimated traces. A React single-page app (`app/`) is built
into the Python package and served by it. Nothing runs on the client but the UI, so the
app is used locally or through `ssh -L`.

**Tech stack:** Python 3.11+, FastAPI, uvicorn. React 19, TypeScript, Vite, Tailwind
v4, shadcn/ui (Radix), Zustand, lucide-react, uPlot, vitest. Fonts bundled with
`@fontsource` (no CDN: the server may be offline).

**Design reference:** `app/design/shell-v3.html` (open it in a browser). It is the
approved look and layout; its data is made up.

## Decisions already made (do not reopen)

- The Qt app (`zephyr gui`) stays untouched and working. The new app is built beside it.
- Scope of this plan: the app shell, the server, remote use, and the Measure path. The
  Train path (labels, train, results) is a later plan; leave its welcome choice visible
  but disabled with the tooltip "Coming soon: use `zephyr gui` for now".
- React + shadcn/ui, dark only.
- One user per server instance. No accounts. The server binds `127.0.0.1` by default and
  every `/api` call needs the session token.
- Videos live on the server. The client never uploads video. It receives one still
  frame per video (for the crop), cropped frames from the feature cache (for review),
  and decimated traces.
- The network is a checkpoint file the user picks on the server (or a `best.pt` of the
  project's runs). No download list. No dataset paths or bucket names in `src/`.
- Quality control shows scores and where they sit among the checkpoint's validation
  windows. **It never shows a verdict** ("reliable", "pass", "fail"): that is zephyr's
  rule (`docs/guides/quality-control.md`, `gui/quality.py`). The mock's "Reliable" tag
  is replaced by the count of windows beyond the reference's good range, on the
  measure's worse side only (a window scoring better than the reference is not counted).

## Global constraints

- `AGENTS.md` in full. In particular: the app only runs commands in
  `gui/worker.py`'s `COMMANDS`, in a local child process; it writes only clip lists and
  new experiments; it never silently re-scores, restarts, creates a project or fills
  the cache (the user agrees first: the server answers `409` with a reason, the UI asks,
  then repeats the call with the confirming field); feature caches are read only
  through `zephyr.features`; clip paths go through `config.canonical`; never guess a
  frame rate.
- No Qt import anywhere under `zephyr/app/`. Reuse the headless modules
  `zephyr.gui.project`, `zephyr.gui.jobs`, `zephyr.gui.quality`, `zephyr.annotate`.
- New Python dependencies only in a new extra: `app = ["fastapi>=0.115", "uvicorn>=0.30"]`.
  `zephyr app` without them exits with the install hint, as `gui.need_ui` does.
  (Test-only: `httpx`, which FastAPI's `TestClient` needs, is in the root `dev` group.)
- Python: `uv run ruff format . && uv run ruff check . && uv run pytest -q` from the
  root must pass. Front end: `npm run check && npm test && npm run build` in `app/`.
- No environment exists yet in this worktree: `uv sync --all-packages --extra cpu --extra ui --extra app`.
  This machine has no CUDA GPU.
- Git: branch `feat/app`. Commit after each finished, tested step. Never push. Stage
  only your own paths by name (`git add app/...` or `git add packages/...`), never
  `git add -A`: two agents share this worktree. If `index.lock` exists, wait and retry.
- UI copy: sentence case, plain words, no explanatory paragraphs on screens. One
  instruction and one primary button per screen. Detail goes in tooltips and panels
  that open on demand. The window never scrolls; only panel bodies do.

## Theme tokens (from the approved mock)

`bg #0D0E10`, `panel #15171A`, `raise #1D2024`, `line #272B30`, `text #E9ECEF`,
`dim #8A9199`, `faint #5B626A`, `accent #6CC4FF` (text on accent `#07212F`),
`good #4CC98A`, `poor #F0706A`, `warn #F2B950`. IBM Plex Sans 12.5px base; IBM Plex
Mono with tabular numbers for values. Radius 6px. Borders, not shadows. Menu bar 34px,
status bar 24px, step rail 144px, side panel 268px.

## Review focus

Each line has a test in the task named.

1. A request without the token, or with a wrong one, gets `401` on every `/api` route,
   including images and the event stream (Task 1).
2. `path` values that are relative, contain `..`, or name a set like `../x` are refused
   with `400`; set names match `^[A-Za-z0-9._-]{1,64}$` (Tasks 1, 3).
3. A folder whose videos have no timestamps file and no frame rate given is refused
   with a message that names the videos; the rate is never guessed (Task 3).
4. Predicting into a set that already has predictions answers `409` with
   `reason: "predictions_exist"`; keeping frames answers `409` with
   `reason: "cache_space"` and the bytes needed and free; nothing starts until the
   call is repeated with the confirming field (Task 3).
5. A job that exits non-zero is reported `failed` with its log reachable, and the page
   that started it shows the last log lines (Tasks 1, 2).
6. A trace of any length returns at most `2 * px` points per series (Task 3).

---

## The API contract

All routes are under `/api`, JSON unless noted. Auth: `Authorization: Bearer <token>`,
or `?token=<token>` (needed for `<img>` and `EventSource`). Errors are
`{"detail": str, "reason"?: str, ...}` with a 4xx status. Paths in JSON are absolute
strings on the server, with forward slashes.

```ts
type Session = {
  version: string; host: string;           // zephyr version, server hostname
  cuda: boolean; device: string | null;    // torch.cuda; device name
  ffmpeg: boolean;                          // ffmpeg and ffprobe found
  project: ProjectInfo | null;
  recent: { path: string; name: string }[];
};
type ProjectInfo = {
  root: string; name: string;
  checkpoints: { path: string; label: string }[];   // the project's best.pt files
  sets: SetSummary[];                                // predictions/<name>/videos.toml
};
type SetSummary = { name: string; videos: number; placed: number; predicted: number };
type FileEntry = { name: string; path: string; kind: "dir" | "video" | "checkpoint" | "file"; size: number | null };
type Listing = { path: string; parent: string | null; entries: FileEntry[];
                 roots: string[] };          // each drive on Windows ("C:/", "D:/"), else ["/"]
type Job = {                               // a chain of commands run in order; one chain runs at a time
  id: string; command: string; command_line: string; label: string;  // command: the running (or stopping) step; command_line: every step, joined with " && "
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number | null;                 // 0..1 when the command prints one
  returncode: number | null;
};
type VideoRow = {
  key: string;            // the recording's key in BoxState, URL-safe (see Task 3)
  stem: string; video: string;
  placed: boolean; by: "user" | "auto" | null; score: number | null;
  box: [number, number, number, number] | null;   // x, y, w, h on the list's frame
  predicted: boolean; has_qc: boolean;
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
```

| Route | Does |
| --- | --- |
| `GET /session` | `Session` |
| `GET /files?path=` | `Listing` of a server folder; no `path`: the user's home. Hidden entries skipped; dirs first, natural order. `video`: `.mp4 .avi .mov .mkv`; `checkpoint`: `.pt` |
| `POST /project/open {path, create?}` | `ProjectInfo`. Not a project and no `create: true`: `409 reason: "not_a_project"` |
| `GET /jobs` | `Job[]`, newest first |
| `GET /jobs/{id}/log?start=0` | `{lines: string[], next: number}`. A job keeps its first 2000 lines and its last 20000; `start` and `next` count every line logged, dropped ones included, and a `start` before a dropped stretch gets one `… N lines dropped …` line in its place (the events replay the same kept log) |
| `GET /jobs/{id}/events` | `text/event-stream`: `event: log` (`{line}`), `event: progress` (`{progress}`), `event: state` (`Job`); on connect it first replays the log so far as `log` events, then the current `state`; closes after the final state (at once for a job already ended) |
| `POST /jobs/{id}/cancel` | `Job` |
| `POST /measure/preview {folder, glob?}` | `{videos: {path, name, has_timestamps}[]}`; `glob` defaults to `*.mp4` |
| `POST /measure/sets {name, folder, glob?, checkpoint, frame_rate?, replace?}` | starts `clips scan --checkpoint` then `annotate --prepare`; `{job: Job}`. Exists and no `replace: true`: `409 reason: "set_exists"` |
| `GET /measure/sets/{name}` | `MeasureSet` |
| `GET /measure/sets/{name}/frames/{key}.png` | the recording's cached frame at the list's frame size, PNG |
| `PUT /measure/sets/{name}/boxes/{key} {cx, cy}` | place the crop centred there (frame pixels), save the list; `VideoRow` |
| `DELETE /measure/sets/{name}/boxes/{key}` | remove the crop, save; `VideoRow` |
| `POST /measure/sets/{name}/boxes/auto` | match the unplaced from the placed (`BoxState.auto`), save; `MeasureSet` |
| `POST /measure/sets/{name}/predict {quality?, keep_frames?, restart?, confirm_cache?}` | `{job: Job}`. `quality` and `keep_frames` default true. See review focus 4 for the `409`s; `restart` is `true` (all again), `false` (only new) or absent |
| `GET /measure/sets/{name}/videos/{stem}/trace?t0=&t1=&px=` | `Trace` for that span (default: all), `px` buckets (default 1200) |
| `GET /measure/sets/{name}/videos/{stem}/crop?t=` | the cropped gray frame nearest `t` (seconds from origin) from the feature cache, PNG; `404` when not cached |
| `GET /measure/sets/{name}/quality?good_f1=` | `Quality`; `404` when the set has no reports |
| `GET /measure/sets/{name}/videos/{stem}/windows?measure=&good_f1=` | `Windows`; `outside` is true when the value lies beyond `good_range` on the measure's worse side: below it for `better: "higher"`, above it for `"lower"`, never for `null` |
| `GET /measure/sets/{name}/export.zip` | the set's `*.prediction.parquet` and `*.qc.json`, zipped |

Measure details (Task 3):

- A malformed body or query (a missing field, a wrong type, `px` outside 1..20000,
  `good_f1` outside 0..1) is `400` with a string `detail`, as every other error.
- `/measure/*` without an open project: `400 reason: "no_project"`.
- `POST /measure/sets` without timestamps and `frame_rate`: `400 reason: "no_timestamps"`
  with `videos: string[]` (the file names). `frame_rate` applies to every video of the
  folder (as `clips scan --frame-rate`). Job label: `Reading the videos of <name>`.
  It writes `crops.json` (the set's checkpoint, Auto's crops) at once; a replaced set
  starts with every crop unplaced.
- A set whose list cannot be opened for its crops (frames not cached yet, checkpoint
  gone, list not on the checkpoint's frame): `400 reason: "not_prepared"`; a set that
  does not say its checkpoint: `400 reason: "no_checkpoint"`.
- `POST .../predict` with a video unplaced: `400 reason: "unplaced"` with `videos`.
  `409 predictions_exist` carries `count`; `409 cache_space` also carries `todo`,
  `cached`, `unknown` (as `gui.project.CacheNeed`). Job label: `Predicting breathing in
  <name>`.
- `POST .../boxes/auto` with nothing placed by hand: `400`. `by` is `"auto"` (with its
  `score`) until that crop is moved or removed; a crop moved in another program shows
  `"user"`.
- `Trace`: `t`, `lo`, `hi`, `onset` hold at most `px` points; with no more samples than
  `px` in the span they are the samples (`lo == hi`). `onset` is `[]` for a network
  without an onset head. A non-finite value is `null`.
- `Trace.rate` (`decimate.rate_bins`): bins with their own `start` and `end`. A breath
  runs from one inhale onset to the next at `1 / its length`; one over 2 s is a pause
  and has no bin (a gap). While 16 of the span's `px` buckets are under 0.5 s every
  breath touching the span is its own bin; wider, the bins are the widest of 0.5, 1,
  2, 5, 10, 15, 30, 60 s that fits in 16 buckets, on multiples of it from 0 (still
  while panning), each the mean rate of the breaths whose middle falls in it (as the
  QC dashboard's rolling mean, which follows the zoom the same way). At most `px`.
- `crop` is `404` until the video is predicted with `keep_frames` and its crop is the
  one it was predicted with (a crop moved since misses the cache).

---

## Files

```text
packages/zephyr/src/zephyr/app/
  __init__.py     CLI (`main`), `need_app`, module docstring with the CLI block
  server.py       `create_app(state) -> FastAPI`: auth, static files, routers
  state.py        `AppState`: project, token, recent projects, `JobManager`
  jobs.py         `JobManager`: chains of `gui.jobs.Job`, log buffer, progress, events
  files.py        the server folder listing
  measure.py      the Measure path: sets, frames, boxes, predict, traces, quality
  decimate.py     `envelope(t, y, t0, t1, px)` and friends (numpy only)
  static/         the built front end (gitignored; in the wheel)
packages/zephyr/tests/test_app_*.py
app/              the React app (see Task 2)
```

`zephyr app [path] [--host 127.0.0.1] [--port 8000] [--no-browser]`: prints
`http://127.0.0.1:8000/?token=...` and opens it unless `--no-browser`. `path` is a
project folder (made a project when new, as `zephyr gui <path>` does). A busy port:
try the next ten, say which was taken.

---

### Task 1: server foundation (Python)

**Files:** create `zephyr/app/{__init__,server,state,jobs,files}.py`,
`tests/test_app_server.py`, `tests/test_app_jobs.py`; modify `cli.py` (an `app`
subcommand like the others), `packages/zephyr/pyproject.toml` (the `app` extra; hatch
`artifacts = ["src/zephyr/app/static/**"]`), root `.gitignore`
(`packages/zephyr/src/zephyr/app/static/`), `uv.lock`,
`tests/test_module_entrypoints.py` / `test_module_docstrings.py` if they enumerate
modules.

**Produces:** every route of the contract down to `POST /jobs/{id}/cancel`;
`AppState(project: Project | None, token: str)`; `JobManager.submit(jobs: list[Job], label: str) -> JobRecord`
(runs them in order, stops at the first failure), `.get(id)`, `.all()`, `.cancel(id)`;
`create_app(state)`; a `client` pytest fixture in `tests/_app.py` giving a `TestClient`
with the token set and a temporary project.

- [ ] Tests first (`test_app_server.py`): `/api/session` without a token is `401`, with
  `?token=` and with the header is `200`; `/api/files?path=../x` is `400`; `/api/files`
  on a temp folder lists dirs first and marks `a.mp4` as `video`, `b.pt` as
  `checkpoint`; `/api/project/open` on an empty folder is `409 not_a_project`, then
  `200` with `create: true` and the folder has `experiments/`; a non-`/api` path
  returns `index.html` when `static/index.html` exists, and a plain "front end not
  built: run `npm run build` in app/" page when it does not.
- [ ] Tests (`test_app_jobs.py`): a chain of two jobs runs in order; a failing first
  job leaves the second `cancelled` and the record `failed` with its log readable;
  `cancel` on a running job gives `cancelled`; a line `... 40%` sets `progress` to
  `0.4` (read `zephyr/progress.py` for what commands print and parse that exactly).
  Use `Job` subclasses or a fake command; do not train anything.
- [ ] Implement. Recent projects persist in the user's config dir (a JSON file under
  `platformdirs`-free code: `~/.config/zephyr/app.json`, `%APPDATA%\zephyr\app.json`
  on Windows), never in a project. Events: an asyncio queue per subscriber, fed from a
  poll loop over `Job.poll()` every 200 ms.
- [ ] `uv run ruff format . && uv run ruff check . && uv run pytest -q`; commit.

### Task 2: front-end foundation (TypeScript)

**Files:** create `app/` (`package.json`, `vite.config.ts`, `tsconfig*.json`,
`index.html`, `components.json`, `.gitignore`, `src/**`).

**Produces:** `src/lib/types.ts` (the contract's types, verbatim), `src/lib/api.ts`
(one typed function per route; reads the token from `?token=` once, keeps it in
`sessionStorage`, strips it from the address bar; `ApiError` carrying `status`,
`detail`, `reason` and the body), `src/store.ts` (Zustand: session, project, current
set name, current step, jobs), the shell and the Welcome flow.

Layout: `src/components/shell/{AppShell,MenuBar,StepRail,StatusBar}.tsx`,
`src/components/{FileBrowser,ConfirmDialog,JobLog}.tsx`,
`src/screens/{Welcome,Videos,Snout,Review}.tsx` (the last three as empty placeholders
that Task 4 fills), `src/components/ui/*` (shadcn).

- [ ] Scaffold Vite + React 19 + TS strict + Tailwind v4 + shadcn/ui, tokens above as
  CSS variables, fonts from `@fontsource/ibm-plex-sans` and `-mono`.
  `vite.config.ts`: `build.outDir = "../packages/zephyr/src/zephyr/app/static"`,
  `emptyOutDir: true`, dev proxy `/api -> http://127.0.0.1:8000`. Scripts: `dev`,
  `build`, `check` (`tsc --noEmit`), `test` (vitest).
- [ ] `AppShell`: grid of menu bar, (rail | canvas | side panel), status bar;
  `html, body, #root { height: 100%; overflow: hidden }`; `user-select: none` on
  chrome. The rail shows the three steps (Videos, Snout, Breathing) with done, current
  and to-do marks; a done step is clickable. No rail on Welcome.
- [ ] `StatusBar`: left, the running job's label, a progress bar when it has one, and a
  button opening `JobLog` (a bottom drawer with the log, "Copy command" and "Stop");
  right, a dot and `session.host`. A failed job turns the label `poor` and opens the
  drawer.
- [ ] `Welcome`: "I want to…" with the two choices and recent projects, as in the mock.
  "Measure breathing in my videos" opens `FileBrowser` (a dialog) to choose or create a
  project folder; a `409 not_a_project` asks "Make this folder a zephyr project?" with
  `ConfirmDialog` and repeats with `create: true`.
- [ ] `FileBrowser`: breadcrumb, entries from `/api/files`, a path field, modes
  `"folder" | "checkpoint"`; keyboard: arrows, Enter opens, Backspace goes up.
- [ ] vitest: `api.ts` sends the token and maps a `409` body to `ApiError.reason`;
  the step rail marks steps from store state. A mock server for development:
  `src/mocks/` with MSW handlers returning contract-shaped data, enabled by
  `VITE_MOCK=1`, so screens can be built and screenshotted without Python.
- [ ] `npm run check && npm test && npm run build`; open the built app with the mock
  and compare each screen with `design/shell-v3.html` in a browser; commit.

### Task 3: the Measure path on the server (Python)

**Files:** create `zephyr/app/{measure,decimate}.py`, `tests/test_app_measure.py`,
`tests/test_app_decimate.py`; modify `server.py` (include the router).

**Consumes:** Task 1's `AppState`, `JobManager`, the `client` fixture. From zephyr:
`gui.project.Project` (`predictions_dir`, `frames_dir`, `cache_dir`, `load_list`,
`checkpoints`), `gui.project.cache_need`, `annotate.open_state(path, frames_dir, remote=True, checkpoint=...)`,
`BoxState` (`select`, `place`, `reset`, `auto`, `is_placed`), `annotate.save_boxes`,
`annotate.load_recording_frames`, `gui.quality.QualityState`, `features.lookup` and
the reader, `predict.SETTINGS` / `SUFFIX`, `quality_control.reference.Reference`. Read
`gui/predicting.py` and `gui/boxes.py`: they are the behaviour to match.

**Produces:** every `/measure/*` route of the contract.

- A set is `predictions/<name>/videos.toml` (`gui.predicting.VIDEO_LIST`); `--out` is
  its folder.
- `key`: `BoxState` keys are recording ids that may hold `/`, `#` and `:`. The API
  key is the URL-safe base64 of that id without padding; decode on the way in.
- `by` and `score`: a crop placed through `PUT` is `"user"`; one placed by `auto` is
  `"auto"` with its score. Keep this in `predictions/<name>/crops.json` (the app's own
  file, not a clip list field). A crop present in the list but absent from that file
  is `"user"`.
- Boxes are edited in process, as the Qt window does, under one lock per set; every
  change saves the list.
- `decimate.envelope(t, y, t0, t1, px) -> (centres, lo, hi)`: `px` equal-width buckets
  over `[t0, t1]`, min and max per bucket, empty buckets dropped.
- `decimate.rate_bins(onsets, t0, t1, px) -> (start, end, hz)`: `Trace.rate` above.
- Calibration comes from the reference's JSON (`onset_calibration`); read
  `quality_control/reference.py` for where it lives and return `null` without it.

- [ ] Tests first, on a synthetic set (`tests/_synthetic.py` and `test_predict.py`
  show how tests make videos and a tiny checkpoint; reuse them): preview lists videos
  and `has_timestamps`; creating a set without timestamps and without `frame_rate` is
  `400` and names the videos; with `frame_rate` it runs and `GET` lists every video
  unplaced; a set name `../x` is `400`; `PUT boxes` then `GET` shows `placed`, `by: "user"`
  and the box, and the TOML on disk holds it; `auto` fills the rest with `by: "auto"`;
  `frames/{key}.png` is a PNG of the list's frame size; `predict` on a set with
  predictions is `409 predictions_exist` until `restart` is given; with `keep_frames`
  and no `confirm_cache` it is `409 cache_space` with `need_bytes` and `free_bytes`;
  after a real (tiny) prediction, `trace?px=50` has at most 100 points per series,
  times starting at 0, and `inhales` inside `[0, duration]`; `crop` is `404` without a
  cache entry; `quality` is `404` without reports; `export.zip` holds one parquet per
  predicted video.
- [ ] `test_app_decimate.py`: a spike one sample wide survives in `hi`; `px` larger
  than the samples returns the samples; an empty span returns empty arrays.
- [ ] Implement; ruff, pytest; commit.

### Task 4: the Measure screens (TypeScript)

**Files:** fill `src/screens/{Videos,Snout,Review}.tsx`; create
`src/components/{TraceView,SeekBar,CropView,QualityPanel,MeasureRows,ReliabilityPlot,CheckpointPicker}.tsx`,
`src/lib/{trace,format}.ts` with tests; extend `src/mocks/`.

**Consumes:** Task 2's shell, `api.ts`, store, `FileBrowser`, `ConfirmDialog`.

- [ ] **Videos.** Bar: "Choose your videos". Canvas: the folder browser inline (left;
  folders and videos only, at most 300 rows then "and N more") and what
  `/measure/preview` found (right: count, how many lack a timestamps file, the names
  cut in the middle). Files resets to `*.mp4` on a new folder; above 50 videos, "Use all
  N videos?" is asked first. When some lack one, a single field "Frames per second" appears and is
  required. A checkpoint row with `CheckpointPicker` (the project's checkpoints, or
  "Choose a file…"). Primary: "Use these N videos" → `POST /measure/sets` (name: the
  folder's name, made unique), follow the job, then go to Snout. `409 set_exists` asks
  before replacing.
- [ ] **Snout.** As the mock: the frame fills the canvas, the crop is drawn over it at
  the network's size (not resizable: drop the mock's − and + buttons), a click places
  it (`PUT`, optimistic), the strip below shows every video with a dot (`good`: placed
  by you, `warn`: placed automatically, `faint`: to place). Keys: click, arrows nudge
  1 px (Shift: 10), `N`/`P` next and previous, `R` remove, `A` auto. Primary: "Place
  the rest for me" (`POST auto`) while any is unplaced, then "Predict breathing" →
  `POST predict`, handling both `409`s with `ConfirmDialog` ("Predict all again" /
  "Only the new ones"; "Keeping frames needs 1.2 GB; 212 GB free. Continue?").
- [ ] **Review.** As the mock, without a verdict tag. Bar: previous, video name, next;
  "N of M windows beyond the good range" in `dim` when there is a reference (tooltip: the
  measure counted and its side); Quality
  (toggles the side panel); Export (downloads `export.zip` and shows the server
  folder). Body: `CropView` (image from `/crop?t=` at the playhead; hidden when `404`)
  and `TraceView`. Bottom: play, `SeekBar` (whole-video envelope, windows `outside`
  as a thin `poor` strip under it, the visible span as a handle), time.
- [ ] `TraceView` on uPlot: one stroked line through each bucket's min and max
  (`lib/trace.ts` `envelopePath`: the extreme nearer the point before first, so a slope
  is one line and a one-sample spike still shows; a filled envelope far out, the
  samples when zoomed in), never two lines with a band between them; inhales as ticks along the top; windows `outside`
  as a 4px `poor` strip along the bottom edge; a playhead. Wheel zooms about the cursor, drag pans, double-click resets.
  It refetches `/trace` for the visible span (debounced 80 ms, stale replies dropped)
  and keeps the last data on screen meanwhile. Play advances the playhead in real
  time and scrolls the view.
- [ ] `QualityPanel` (side panel, 268px): the count line; "Against videos with a known
  answer": legend, then `MeasureRows` for the first three measures and "All N
  measures" to expand; each row three boxes (5–95% whisker, 25–75% box, median tick)
  for `good`, `poor` and this video, with the video's median as a number. A "Split at
  true F1 ≥" number field (default from `good_f1`) refetches. "Network calibration":
  `ReliabilityPlot` (predicted against observed, diagonal, dot area by `n`) with
  precision and ECE raw → fitted. Without a reference: one line, "This network has no
  reference; videos are shown against each other."
- [ ] vitest for `lib/trace.ts` (view maths: zoom about a point, clamp to the video,
  bucket count for a width) and `format.ts`. Build; screenshot each screen with the
  mock and compare with the design; commit.

### Task 5: join, prove, document

**Consumes:** everything above.

- [ ] Build the front end, start `zephyr app` on a scratch project, and drive the whole
  path in a browser (Playwright): welcome → project → videos → crops → predict →
  review → quality → export. Fix every mismatch between the two halves at its source.
  Test data goes in `scratch/` (gitignored), never in the repo: the tutorial's
  prediction video and a published run (`best.pt` and `qc-reference.json`), with
  `aws s3 cp --no-sign-request`; the tutorial page `docs/tutorial/index.md` gives the
  video's bucket path and the user gave the run's. CPU only: use a short clip of the
  video (cut with ffmpeg) so prediction takes minutes.
- [ ] Remote check: start with `--no-browser --port 8123`, open it from a second
  browser profile with only the printed URL, confirm a tab without the token gets the
  "open the link `zephyr app` printed" page, and that a job keeps running when the tab
  closes and is shown again on return.
- [ ] `tests/test_app_e2e.py`: the path on the synthetic set through the HTTP API
  alone (no browser), marked to skip when `fastapi` is missing.
- [ ] CI (`.github/workflows/zephyr-cicd.yml`): a job that runs the front end's
  `check`, `test` and `build`; the wheel build runs `npm ci && npm run build` first so
  `static/` is in the wheel; the Python tests install the `app` extra.
- [ ] Docs: `docs/reference/web-app.md` (launching, the remote recipe
  `ssh -L 8000:localhost:8000 host` then `zephyr app --no-browser`, what it writes,
  keys), a row in `docs/reference/commands.md`, the `app` extra in
  `docs/installation.md`, a section "The browser-served app (`zephyr.app`, `app/`)" in
  `AGENTS.md` restating the rules above, and the nav entry in `zensical.toml`. Do not
  add screenshots by hand (`scripts/docs_screenshots.py` owns them); say in the page
  that screenshots follow.
- [ ] All checks green; commit.

---

## Round 2: the owner's feedback after using the app (design: `app/design/shell-v4.html`)

`shell-v4.html` replaces `shell-v3.html` as the design reference for Welcome, Videos and
Breathing (the first three tabs; the "Train:" tabs are a proposal, not to be built yet).
The owner's words: the welcome screen should list "Resume a project" with up to five
recent projects indented under it, and "Open a project…" that asks for a folder; the
Videos step of an existing set "doesn't tell me which videos I have"; the Breathing
view "looks great but it is so large", the space should also show the rate, the
quality measures in windows (as `zephyr-qc-dashboard` does), a toggle for the DSP peak
detection, and the head's onset probability; "at no point can I see the clips of the
videos"; the top bar is too small; and there should be a log viewer "that emits
anything relevant".

### Contract additions (types in `app/src/lib/types.ts` must match)

```ts
// Session.recent: at most 5, newest first
type Recent = { path: string; name: string; opened: string | null };  // ISO time last opened

type LogEntry = {
  seq: number; time: string;                       // ISO, server clock
  source: "app" | "command" | "output";            // what the app did | a command line it ran | a command's own output
  level: "info" | "warning" | "error";
  text: string; job: string | null;
};

// Trace gains (all times seconds from origin, within the requested span):
//   peaks: number[]; troughs: number[];           // DSP peaks and troughs of the trace, [] when not available
//   rate: { start: number[]; end: number[]; hz: number[] };  // breathing rate from the network's inhales as bins (below)

type Clock = {            // maps trace time to the original video, without any frame rate
  duration: number;       // the container's duration, seconds
  frames: number;         // the container's frame count
  t: number[]; frame: number[];   // at most 2000 points of (trace time, frame index) from the prediction's `frame` column
};

type Outside = { good_range: [number, number] | null;
                 counts: Record<string, number> };   // by stem: windows beyond the good range (as Windows' `outside`); a video without windows is absent

type Fragments = {        // a fragmented MP4's pieces (zephyr.app.mp4)
  mime: string;           // 'video/mp4; codecs="avc1.64002a"'
  init: [number, number]; // byte range [start, end) of ftyp + moov
  fragments: [number, number, number][];   // [decode time in seconds, start byte, end byte) per moof + mdat, in file order
};
```

| Route | Does |
| --- | --- |
| `GET /log?after=<seq>` | `{entries: LogEntry[], next: number}`: the kept entries with `seq > after`, oldest first; `next` is the newest `seq` logged (the next `after`). The server keeps the last 5000. Without `after` (or `after=0`), and with an `after` beyond `next` (a restarted server), every kept entry: the history the app reads when it opens |
| `GET /log/events?after=` | `text/event-stream`, `event: entry` with a `LogEntry` (its `id:` is the `seq`); only what comes next unless `after` (or `Last-Event-ID` on a reconnect) asks for the kept entries after it first |
| `GET /measure/sets/{name}/videos/{stem}/media` | the original video file, with HTTP `Range` support, for a `<video>` element |
| `GET /measure/sets/{name}/videos/{stem}/clock` | `Clock`; `404` before the video is predicted |
| `GET /measure/sets/{name}/outside?measure=&good_f1=` | `Outside`: every video's count of windows beyond the good range in one request, for the Breathing list (a request per video floods a tunnel on a large set); the server reads the set's reports once and keeps them while none changes |
| `GET /measure/sets/{name}/videos/{stem}/fragments` | `Fragments \| null`: a fragmented MP4 of one H.264 track lists its pieces, which the client fetches from `/media` by `Range` and feeds to Media Source Extensions (a `<video>` reading such a file itself reads every `moof` first: minutes through a tunnel); `null` for any other video, which the browser reads whole |
| `POST /measure/sets/{name}/videos {paths, frame_rate?}` | add videos to the set's list (`clips.update_clip_list`), then `annotate --prepare`; `{job: Job}` |
| `DELETE /measure/sets/{name}/videos/{key}` | take a video out of the set's list (its prediction files are kept); `MeasureSet` |

The log records, as `app`: a project opened or made, a set made or replaced (how many
videos, how many with timestamps), videos added or removed, a crop placed or removed,
what Auto placed and its lowest match, a prediction asked for and what the user
confirmed, a job queued, started, finished (with its duration) or failed (as `error`, ending with the command's last output line: what went wrong),
and any `5xx` the server answered. As `command`: each command line as it starts. As
`output`: each line a command prints (`warning` when the line says so). The client seeks
the video with `currentTime = frame / frames * duration`; it never reads a rate from the
stream.

### Also in this round (from the code review)

- `export.zip` and `predictions_exist`'s `count` cover only the videos in the set's
  current list; the "Replace" dialog says "Its crops are replaced. Predictions already
  made are kept."
- `checked_stem` rejects `:`; a set name must start and end with a letter or digit and
  must not be a Windows device name.

---

## Round 3: knobs the desktop app has (timestamps, the list as text, Advanced, the split)

### Contract additions (types in `app/src/lib/types.ts` must match)

```ts
type ListText = { text: string;      // a set's predictions/<name>/videos.toml
                  version: string };  // SHA-256 of the file's bytes, named again when saving
type ListSaved = ListText & {
  outdated: string[];    // stems predicted already whose clip the saved list predicts otherwise (their files are kept)
  job: Job | null;       // `annotate --prepare` when a video of the list has no cached frame yet
};
```

| Route | Does |
| --- | --- |
| `POST /measure/preview {folder, glob?, timestamps?}` | as before; `timestamps` (default `{stem}.parquet`, `Derive().timestamps`) decides `has_timestamps`. A template outside the video's folder (absolute, `..`, starting `-`) or over fields other than `{stem}`/`{group}` is `400` |
| `POST /measure/sets {…, timestamps?}` | as before; a `timestamps` other than the default is passed as `clips scan --timestamps` unless `frame_rate` is given (then every video is on the rate, as the Qt Predict page does) |
| `GET /measure/sets/{name}/list` | `ListText` |
| `PUT /measure/sets/{name}/list {text, version, overwrite?}` | `ListSaved`. The text is written beside the list and loaded as `Project.load_list` loads it (and resolved); one that does not load is `400 reason: "invalid_list"` with the loader's message and nothing replaced. A list whose bytes are no longer `version` is `409 reason: "list_changed"` with the current `version` unless `overwrite: true`. Then it replaces the list atomically. Nothing is predicted again or deleted |
| `POST /measure/sets/{name}/check` | `zephyr clips check <list>` as a job; `{job: Job}`. Label: `Checking the files of <name>` |
| `POST /measure/sets/{name}/predict {…, head_threshold?, device?}` | as before; `head_threshold` in (0, 1) is `--head-threshold`, `device` (`cpu`, `mps`, `cuda`, `cuda:N`) is `--device`, each only when given; with quality control, a `head_threshold` other than the one the checkpoint's `qc-reference.json` was calibrated at is `400 reason: "threshold_not_calibrated"` with `calibrated_at` (what `predict` refuses after loading the network). The quality-control window (`QualityParams.window_s`) has no `predict` flag and is not offered |

UI: the Videos step's Files pattern has **Timestamps** beside it. A set's Videos step
has **Edit as text** (and **File › Edit the set's list as text…**): the list in a
monospace textarea with Save, Reload and Check files (on the saved list, disabled while
there are unsaved edits); the loader's message under it; unsaved text kept in memory
across steps and asked about before it is dropped or the page closed. Snout has
**Advanced** beside **Predict breathing** (onset threshold, device), in memory only.
The quality panel has a **Measure** picker (shared with the quality track) and the
split field steps by 0.05 with the arrow keys.

The rate and quality tracks are square bins, as the QC dashboard's per-window strip:
each bin (a `Trace.rate` bin, a `Windows` window) is a bar from its own start to its
own end, up from the track's bottom to its value (`lib/bins.ts` `binRects`), so a
missing one is a gap and overlapping ones overlap; quality bars beyond the good range
are `poor` with the strip under them, the good range stays a faint band. Hovering
either track names the bin's span and value (scores only).

## Round 4: choosing several videos, a list view, per-video settings

### Contract additions

```ts
type VideoRow = { …;                   // as before, plus
  timestamps: boolean | null;          // its timestamps file exists; null: on a frame rate instead
  frame_rate: number | null;           // Clip.frame_rate
  duration: number | null;             // seconds, from the timestamps (else the prediction) parquet's statistics
  frame: [number, number] | null;      // a frame of its own (input scale), else the set's
  input_scale: number;                 // its frame's width over the set's (1: the set's frame)
};
```

| Route | Does |
| --- | --- |
| `POST /measure/sets/{name}/videos/remove {keys}` | `MeasureSet`. Takes the videos out of the list in one write (`update_clip_list(remove=…)`), and their marks out of `crops.json`. Unknown key: `404`; every video: `400` (a list keeps one clip). Files (videos, predictions, reports) are kept. `DELETE …/videos/{key}` is the same for one |
| `POST /measure/sets/{name}/videos/settings {keys, input_scale?, frame_rate?}` | `MeasureSet`. `input_scale` (0.05–16) gives each video a frame of its own as the Qt Boxes window does (the crop keeps its pixel size); `frame_rate` (> 0) is written as the clips' `frame_rate`, `null` takes it off (timestamps again). Neither given: `400`. The crop size and the list's frame are not settable |

A video taken out of a set no longer counts in `/quality` or `/outside`, though its
`.prediction.parquet` / `.qc.json` stay in the set's folder.

UI: the set's Videos step selects with click, Ctrl/Cmd-click, Shift-click, Ctrl+A and
Escape; double-click or Enter opens. **Remove N videos** (and Delete) asks first and
says no file is deleted. **Thumbnails | List** (in memory): the list has a row per video
(name, path cut in the middle with the full path on hover, length, fps, timestamps,
snout, predicted). Snout has **Settings**: a side panel with input scale and frame rate
for the current video or the selection holding it, and the crop and frame read-only.

## Round 5: a new inference project, the set's network, Change network

### Contract additions

```ts
type SetSummary = { …; checkpoint: string | null };   // the set's network (crops.json, else predictions.json, else the list's note)
type CopyPlan = {
  videos: number; placed: number;
  carry: boolean;                 // the crops (and frames of their own) come along: same frame and crop size
  why: string | null;             // why they do not
  frame: [[w, h], [w, h]];        // the set's, the network's
  crop: [number | null, number];  // the set's (null: none placed), the network's
};
type CopyMade = CopyPlan & { name: string; carried: boolean; job: Job | null };
```

| Route | Does |
| --- | --- |
| `POST /measure/sets/{name}/copy/plan {checkpoint}` | `CopyPlan`; nothing written. A file that is not a network to predict with: `400 reason: "bad_checkpoint"` with the message `clips scan --checkpoint` would give |
| `POST /measure/sets/{name}/copy {checkpoint, name}` | `CopyMade`. Writes `predictions/<name>/videos.toml` (the set's list with the network's `[preprocess]` and note; boxes and frames of their own kept only when `carry`; frame rates, timestamps and every other field kept) and its `crops.json`, after loading the new list. A `<name>` folder that exists: `409 reason: "set_exists"`; a bad checkpoint: `400 bad_checkpoint`, nothing written. The set copied is only read. `job` is `annotate --prepare` when a video has no cached frame (frames are the project's, so usually none). Nothing is predicted |

The feature cache needs nothing: its entries are keyed by video, timestamps, recipe and
box, so a copy for a network of the same `[preprocess]` and crop reads the old set's
entries, and another recipe or crop writes its own (the predict `cache_space` ask says
how much).

UI: Welcome has **New inference project…**: a folder (asked to be made a project), then
**Which network?**, then the Videos step, which lands on Snout. The top bar shows the
open set's network (full path on hover) with **Change network…** (also in File); the set
switcher shows each set's network. Change network states the new set's name
(`<set>-<network>`, editable, checked), how many videos, and whether the crops come
along, then lands on Snout.

## Round 6: TOML highlighting, choosing the visible window, the output folder

The owner's words: "I want highlight in the text files since they are tomls"; on the
Breathing step "to be able to select with drag and drop the window I want to see and
set the window size I want to see at any given time"; and "a button that is called 'see
output folder' that shows all the output parquet files that were created".

### Contract additions (types in `app/src/lib/types.ts` must match)

```ts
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
```

| Route | Does |
| --- | --- |
| `GET /measure/sets/{name}/outputs` | `Outputs`: the set's folder (`predictions/<name>/`, found by the set's name, never a client path), its files only (hidden ones and subfolders skipped). Read-only: nothing is moved, deleted or sent; the files themselves download only through `export.zip`. A file of a video taken out of the list stays, `listed: false` |

UI, the list editor: the textarea becomes CodeMirror 6 (`components/TomlEditor.tsx`,
`@codemirror/legacy-modes`' TOML mode, the theme tokens, IBM Plex Mono, line numbers),
loaded with `React.lazy` so it is a chunk of its own fetched the first time a list is
edited. Save, Reload, Check files, the `list_changed` ask and the unsaved-text guard are
unchanged. When the `invalid_list` message names a line (tomllib's `(at line N, column
M)`, tomlkit's `at line N col M`), that line is marked; a message naming none (a field
error) marks none.

UI, choosing the window (Breathing): the whole-video bar under the tracks (`SeekBar`)
becomes the overview, at the same height (no row is added, so 1100x620 still fits):
its envelope from the `OVERVIEW_PX` trace already fetched (no new request), the visible
window as a box. Dragging across it draws a band and sets the window once, on release;
dragging the box moves the window and its edges (6 px) resize it, live; a click outside
the box keeps today's behaviour (window centred there, playhead with it). It is a
focusable `slider` ("Visible window"): arrows move by a tenth (Shift: a whole window),
Home/End, +/− halve and double. On the tracks, Shift+drag draws a band and zooms to it
on release (Escape lets it go); plain drag still pans (`components/trackPointer.ts`).
Beside the overview, **Window length in seconds**: shows the length on every view
change, Enter applies a typed length about the centre, clamped (`trace.spanView`), with
presets 1 s, 5 s, 10 s, 30 s, 1 min, All. All of it moves the one `TraceModel` view, so
`/trace` is still asked once the view settles (80 ms debounce), never per mouse move.

## The Train path (server, contract and mocks; screens to come)

The owner's words: after Videos and Snout, the Train path is **Labels**, **Split**,
**Train** and **Results**; Labels is the Qt Breathing editor with everything visible
(option B of `app/design/labels-options.html`); "as long as users override the file
themselves" an existing experiment may be replaced from the text editor; on the Train
path the Snout step's crop size and "Downsample to" are free; Results ends with "use
this network".

### How the two paths share a project

One project folder, as the desktop app's: the Train path's **lists** are the clip lists
at its root (`<project>/<name>.toml`, what the Qt Clips page writes: `clips scan`
without `--checkpoint`, so nothing is fixed by a network); `experiments/<name>.toml`,
`frames/`, `cache/` and `runs/<experiment>/[smoke/]<fold>/seed-<n>/` are shared with the
Qt app, which opens the same folder. The Measure path's sets stay in
`predictions/<set>/`. `ProjectInfo` gains `lists` and `experiments`; `checkpoints`
already holds every `best.pt` under `runs/`, so a run trained here is a network the
Measure path offers at once. **Use this network** is `RunSummary.checkpoint` handed to
the existing `POST /measure/sets` (New inference project) or
`POST /measure/sets/{name}/copy` (Change network); no new route.

Routes live in three modules, all under `/api/train`, all behind the token:
`app/lists.py` (lists, their crops: Videos and Snout), `app/labels.py` (Labels),
`app/train.py` (Split, Train, Results). `Lists` (one `BoxState` per list, under a lock)
is shared by the three routers.

### The screens (2-3 lines each; built later)

- **Videos** (Train): a folder, its files' naming (`[derive]`: pattern, timestamps,
  thermistor), preview (session and sensor per video), the frame ("Downsample to":
  native, 1/2, 1/3, 1/4 or W×H), a name; makes the list and caches one frame each.
- **Snout** (Train): the Measure Snout screen on a `BoxSet`, with -/+ (8 px), the frame
  choices, exclude, copy previous, own crop per part, input scale and frame rate per
  video enabled (they are disabled on Measure, where the network fixes them).
- **Labels**: option B. Left: videos with marks and filters; centre: raw, processed,
  rate+amplitude and overview tracks with spans and markers; right: Events/Spans tabs,
  counts, three distributions with the band, the detector and its parameters, marks,
  previous/next; Methods and Selection tabs for the bulk tools; Save.
- **Split**: the list's sessions into train / stop-early / test (percentages and draw,
  or by hand), seeds, epochs, steps per epoch, device, precision, data workers, a
  name; Write experiment. **Edit as text** opens the experiment in the list editor.
- **Train**: the experiment, Smoke run / Run / Resume, snippets on/off (clips ×
  seconds), each ask answered in place; the running run's curves (train/val loss,
  xcorr, F1s) from its history stream, the snippet gallery, the job log, Cancel.
- **Results**: runs (real, then smoke), per run its scores by group and by clip, the
  curves, a clip's saved trace against its sensor, Score its test groups / Score on
  another list, **Use this network**.

### Navigation and who owns what (front end)

The step rail shows the path the user is on (`pathOf(screen)`): Measure's three steps,
or Train's six (`train-videos`, `train-snout`, `labels`, `split`, `run`, `results`). A
quiet Measure / Train switch sits above the rail (and in View); switching picks the
other path up where it was left (Measure: `resumeStep`; Train: the open list's first
step not done). On the Train path the menu bar's set picker becomes the clip-list
picker (the open list, remembered per project; "New clip list…"). A Train step opens
once its input exists: Snout a list with clips, Labels one with a sensor, Split crops
and a sensor, Train an experiment (`ProjectInfo.experiments`), Results a run (`GET
/train/runs`, read on entering the path). Welcome's "Train a network on my setup" opens
(or chooses) a project, then its list on Videos, or the new-list flow when it has none.

Three screen areas, each in its own files: **lists** (Videos, Snout:
`lib/api/lists.ts`, `stores/lists.ts`, `components/train-lists/`), **labels**
(`lib/api/labels.ts`, `stores/labels.ts`, `components/labels/`) and **train** (Split,
Train, Results: `lib/api/train.ts`, `stores/train.ts`, `components/train/`), with the
screens in `screens/train/`. Navigation is `lib/trainNav.ts` and the shell.

### Contract (types in `app/src/lib/types.ts` must match)

```ts
type ProjectInfo = { …; lists: ListSummary[]; experiments: string[] };   // root *.toml; experiments/*.toml stems
type StepState = { state: "todo" | "partly" | "done"; detail: string };
type ListSummary = {
  name: string; path: string;            // <project>/<name>.toml
  clips: number; sensed: number; boxed: number; groups: number;   // clips in use; with a sensor; with a crop; sessions
  error: string | null;                  // it does not load (or its name is not one the app uses)
  steps: { clips: StepState; boxes: StepState; labels: StepState };   // the Qt project panel's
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
  excluded: boolean;                     // marked exclude (Boxes' x): not in use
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
  status: string;                        // gui.project.run_status: "12 of 40 epochs, best.pt from epoch 9, not scored" ("" before its first epoch)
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

Lists and crops (`/api/train`, `app/lists.py`):

| Route | Does |
| --- | --- |
| `GET /train/lists` | `ListSummary[]` |
| `POST /train/preview {folder, glob?, pattern?, timestamps?, thermistor?}` | `TrainPreview`; a pattern that does not compile: `400 bad_naming` |
| `POST /train/lists {name, folder, glob?, pattern?, timestamps?, thermistor?, divisor? \| target_size?, frame_rate?}` | `{job}`: `clips scan` (no `--checkpoint`) then `annotate --prepare`, label `Reading the videos of <name>`. A name that is not 1-64 of `[A-Za-z0-9._-]`: `400`; names not matching the pattern: `400 bad_naming` with `videos`; a video without its breathing file (`clips scan` refuses it: make the list without it, then add it): `400 no_sensor` with `videos`; no timestamps and no `frame_rate`: `400 no_timestamps` with `videos`; `<name>.toml` exists: `409 list_exists` |
| `GET /train/lists/{name}/list`, `PUT … {text, version, overwrite?}` | `ListText` / `ListSaved`, as a set's list: `400 invalid_list`, `409 list_changed` with `version`; `outdated` is always `[]` (nothing is predicted) |
| `POST /train/lists/{name}/check` | `{job}`: `clips check` (the Videos step reads each clip's result from the job's log: `ok `/`BAD` lines, then `- <problem>` lines) |
| `POST /train/lists/{name}/videos {paths, frame_rate?}` | Add videos: `{job}` (`annotate --prepare`, label `Reading the videos added to <name>`). Named by the list's `[derive]`; one without its breathing file goes in `thermistor = false`. All listed already: `400`; names not matching the pattern: `400 bad_naming` with `videos`; no timestamps and no `frame_rate`: `400 no_timestamps` with `videos` (a rate given is every new video's) |
| `POST /train/lists/{name}/videos/remove {keys}` | Remove (every part of each recording; the files stay): `BoxSet`. Every recording: `400`; an unknown key: `404` |
| `GET /train/lists/{name}/groups` | `GroupsInfo`: the sessions in use, in file order |
| `GET /train/lists/{name}/boxes` | `BoxSet`; frames not cached: `400 not_prepared` (then `POST …/frames/prepare`) |
| `POST /train/lists/{name}/frames/prepare` | `{job}`: `annotate --prepare` |
| `GET /train/lists/{name}/frames/{key}.png?part=` | that part's cached frame at its frame size |
| `PUT /train/lists/{name}/boxes/{key} {cx, cy, part?}` | place (Boxes' click), save; `BoxSet` |
| `DELETE /train/lists/{name}/boxes/{key}?part=` | remove (`r`), save; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/exclude {value}` | `x`; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/copy-previous` | `c`; `BoxSet` |
| `POST /train/lists/{name}/boxes/{key}/own {value, part}` | `o`: that part's own crop; `BoxSet` |
| `POST /train/lists/{name}/boxes/auto` | `a`; none placed by hand: `400`; `BoxSet` |
| `POST /train/lists/{name}/boxes/size {box_size \| delta}` | `[ ]`, -/+: every crop, clamped to 16..the frame; `BoxSet` |
| `POST /train/lists/{name}/boxes/target {size \| divisor}` | "Downsample to": the list's frame, crops rescaled; `BoxSet` |
| `POST /train/lists/{name}/videos/settings {keys, input_scale?, frame_rate?, part?}` | as Measure's; `BoxSet` |

Every crop change saves the list at once (as the Qt Boxes window) and logs a line.

Labels (`/api/train/lists/{name}/labels`, `app/labels.py`): the draft (a
`TuneState`) lives on the server until Save. All but `trace` answer with `Labels` or
`LabelAnalysis` so the client never computes events. Band: `?band_lo=&band_hi=` (2, 15).

| Route | Does (Qt control or key) |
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

Split, Train and Results (`/api/train`, `app/train.py`):

| Route | Does |
| --- | --- |
| `POST /train/split {list, shares?, draw?}` | `Split` (Auto split, `gui.project.split_groups`): nothing written; too few sessions: `400` |
| `GET /train/experiments`, `GET /train/experiments/{name}` | `ExperimentSummary[]` / `ExperimentSummary` |
| `POST /train/experiments {name, list, train, val?, test, seeds?, epochs?, steps_per_epoch?, device?, amp?, num_workers?}` | Write experiment (`Project.new_experiment`, validated first); `test` is a list (one group "test") or `{name: groups}`; epochs and steps only when not `TrainParams`' defaults. Exists: `409 experiment_exists`; does not validate (a clip without a crop, an unknown group…): `400 invalid_experiment`, nothing written |
| `GET /train/experiments/{name}/cache` | `CacheNeed` (`{need_bytes, free_bytes, todo, cached, unknown}`, what `409 cache_space` carries): what preprocessing its lists would add, shown before anything is asked; nothing written |
| `GET /train/experiments/{name}/text` | `ExperimentText` |
| `PUT /train/experiments/{name}/text {text, version, overwrite?, replace?}` | `ExperimentSaved`. Checked in this order: does not load: `400 invalid_experiment`; changed on disk since read (`version`): `409 experiment_changed` with `version`; exists and no `replace`: `409 experiment_exists` with `runs` (how many were trained from it: they keep their `config.json`). `version: null` makes a new one |
| `POST /train/preprocess {experiment \| list, confirm_cache?}` | `{job}`: `preprocess`; `409 cache_space` (`need_bytes`, `free_bytes`, `todo`, `cached`, `unknown`) unless confirmed |
| `POST /train/runs {experiment, mode, snippets?, device?, amp?, restart?, rescore?, confirm_cache?}` | `RunStarted`. `mode`: `smoke` (`run --smoke --restart`), `run` (`run --restart`), `resume` (`run --resume`); always `--save-traces`. `snippets` (`{clips: 4, seconds: 20}`, `null` for none) as the Qt checkbox. Asks: runs (or smoke runs) there for smoke/run: `409 runs_exist` (`smoke`, `runs: {label, status}[]`) until `restart`; finished runs for resume: `409 rescore` (`runs`) until `rescore`; `409 cache_space` until `confirm_cache` (preprocess then chained first). Runs outside `runs/`: `400 runs_outside` |
| `POST /jobs/{id}/cancel` | Cancel (existing route) |
| `GET /jobs/{id}/snippets` | `{snippets: Snippet[]}`: the last 50 a run printed (never saved); live as `event: snippets` on `/jobs/{id}/events` |
| `GET /train/runs?experiment=` | `RunSummary[]`, real runs first; queued ones of jobs started here included |
| `GET /train/runs/{id}` | `RunSummary`; a run a job of this server is about to train answers (and streams) before its folder exists. `id` is the folder's path, URL-safe base64 without padding (as a video's key): Results opens a run folder from elsewhere by its path, read only (`evaluate` answers `400 runs_outside`) |
| `GET /train/runs/{id}/history?after=` | `History` (non-finite as null) |
| `GET /train/runs/{id}/events?after=` | `text/event-stream`: `history` (`History`, rows since) and `status` (`RunSummary` without `modified`, when it changes), every second; never ends by itself, ends when the server stops |
| `GET /train/runs/{id}/scores/{source}` | `RunScores`: `test` or a list's stem; `404` without |
| `GET /train/runs/{id}/trace?clip&px&t0&t1` | `ScoredTrace` (saved `traces/`); `404` without |
| `POST /train/runs/{id}/evaluate {list?, rescore?, confirm_cache?, device?}` | `{job}`. No `list`: its test groups (`run --evaluate-only --folds --seeds [--smoke] --save-traces`); a `list`: `evaluate --checkpoint best.pt --clips --out scores/<list>.json`. Asks: the file exists: `409 rescore` with `file`; `409 cache_space`. `400 runs_outside`, `no_checkpoint`, `not_an_experiment_run` |

Every ask-first reason is a `409` with `reason`; the UI asks with the numbers it
carries and repeats the call with the confirming field: `list_exists` (rename),
`list_changed` (`overwrite`), `experiment_exists` (rename, or `replace` from the text
editor), `experiment_changed` (`overwrite`), `runs_exist` (`restart`), `rescore`
(`rescore`), `cache_space` (`confirm_cache`).

The text editor: `ListEditor` is to take a `source` (load, save, the reasons it handles,
an optional `replace` ask) so the same component edits a set's list, a Train list and
an experiment; the `invalid_experiment` message marks its line as `invalid_list`'s does.

Measured on the synthetic 20 s clips (500 Hz sensor, this laptop's CPU): `PUT
…/detector` recomputes one video's events, counts and distributions in the `took_ms`
it returns: 25-43 ms on the server (median about 27 ms), about 32 ms round trip,
over ten changes against a real `zephyr app` on CPU. Fast enough to apply on each
parameter change without a separate Apply step, though the Qt button stays.

Measured on real data (a GPU workstation, through an SSH tunnel; 12 five-minute 240 Hz
face clips of 6 sessions, 360×270, 96 px crops): the list made and a frame of each read
in 11 s; Labels' first load 0.6 s; `PUT …/detector` 115-200 ms on the server, 0.6-0.7 s
from the keystroke (250 ms of it the typing pause); a span 0.35-0.45 s, undo 0.2 s;
zoom, pan and the overview at 56-57 frames per second; suggestions for 12 clips a few
seconds; Save under 1 s. Preprocess 795k frames in 2.5 min (about 5,300 frames/s,
1.8 GB); smoke test 77 s; 100 steps an epoch 36-47 s with validation each epoch;
`predict --quality-control` of 2 clips 38 s with their frames cut.

# Working in zephyr

Rules for coding agents. Behaviour is documented in the READMEs, `docs/` and the pydantic
models; this file only says what must not be done.

## Code

- No dataset specifics in `src/` (paths, split names, cameras, sessions, layout).
- Never weaken a loading or `evaluate` check to make a config pass; fix the config.
- Paths that identify a clip go through `config.canonical`, never `str()` or a raw
  comparison.
- Never use a frame rate the user has not confirmed; the app may prefill one read from
  the file's metadata, marked as such. A video with no timestamps is given one.
- Feature caches are read only through `features.reader`.
- A recording's timestamps and breathing sensor are read only through
  `signal.read_table`, parquet or CSV by suffix only (no sniffing, no fallback name).
- Code never rewrites existing checkpoints, `config.json` / `args.json`, histories or
  traces. `data/` is read-only.
- The distribution is `zephyr-breathing` (PyPI); the import package and the command stay
  `zephyr`. Its metadata is read only through `zephyr.distribution`. A release's
  version is its tag (`SETUPTOOLS_SCM_PRETEND_VERSION` in `zephyr-cicd.yml`); never
  commit a version.
- Keep the `__path__` extension in `src/zephyr/__init__.py`; never add an `__init__.py`
  at `src/`.
- Zephyr imports no Qt (PySide, PyQt, pyqtgraph) anywhere (`tests/test_boundary.py`);
  placing a crop by hand is the served app's Snout step.

## Browser app (`web/`)

- Zephyr never imports it. Never commit model files; they are release assets listed in
  `web/models.json`.
- A change to what `zephyr predict --video` does is a change here too.

## The served app (`src/zephyr/app/`, front end `app/`)

- It only runs `zephyr` commands (`src/zephyr/app/worker.py`'s `COMMANDS`) in a local
  child process (`src/zephyr/app/command.py`'s `Job`). A step it needs that no command does is a new
  command first.
- It writes only clip lists, a set's `crops.json` and new experiments, never a run
  folder outside its project. A list saved
  from its editor is loaded by zephyr's own loader first and never replaces a file
  changed since it was read without asking (`409 list_changed`). Change network writes
  a new set's folder only (`409 set_exists` when it exists), never the set it copies.
  An existing experiment is replaced only from its text editor, when the user says so
  (`409 experiment_exists` until `replace`); never by a form or another route.
- It never re-predicts, re-scores, restarts a run, fills the cache or makes a project
  without asking: the server
  answers `409` with a `reason`, the UI asks, then repeats the call with the confirming
  field.
- Quality control never shows a verdict ("reliable", "pass", "fail"): scores only.
- A key added to a screen goes into `app/src/tours/shortcuts.ts`; a tour stop points
  at a `data-tour` anchor that exists (`tours/anchors.test.ts`). What the user has seen
  is kept by the server (`/api/settings/tours`), never in the browser's storage.
- `app/src/lib/types.ts` is the API contract: it changes with the server's routes, never
  one without the other.
- Never commit the build output (`src/zephyr/app/static/`).
- Every `/api` route needs the token; never add one that skips it. Paths from the client
  go through `files.checked_path`, never straight to `Path`. A file sent to the browser
  (`media`) is found by stem through the set's list, never from a client path.
- An event stream that does not end by itself ends on `ActivityLog.close` (the server
  stopping), or it holds the exit.

## Making a change

- New behaviour is a new pydantic field with a default that keeps current behaviour.
- Add a test, then run `uv run ruff format . && uv run ruff check . && uv run pytest -q`
  from the root; a change under `app/` also runs `npm run check && npm test && npm run
  build` there.
- Update the relevant README, `docs/` page and this file in the same change. Screenshots
  and the demo come only from `scripts/docs_screenshots.py` (the served app on its
  synthetic project) and `scripts/demo_media.sh`, never mocked or hand-edited; the
  docs describe the workflow and leave each screen's controls to its in-app tour.

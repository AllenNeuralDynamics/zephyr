# app: the front end of `zephyr app`

A React single-page app, served by the Python server `zephyr.app`
(`packages/zephyr/src/zephyr/app/`). The user's guide is
`docs/reference/web-app.md` and the tours (below); the design and the API contract are
in [`PLAN.md`](PLAN.md).

React 19, TypeScript, Vite, Tailwind v4, shadcn/ui (Radix), Zustand, uPlot, CodeMirror 6,
vitest.
Fonts are bundled (`@fontsource`): the server may be offline. Node 22.

## Develop

```bash
cd app
npm ci
```

Against a real server: start one on port 8000, then the dev server, and open
`http://127.0.0.1:5173/?token=<token>` with the token the server printed. The dev
server forwards `/api` to `http://127.0.0.1:8000`.

```bash
uv run zephyr app my-project/ --no-browser     # from the repository root
npm run dev                                    # in app/
```

Without a server: `npm run dev:mock` answers every route from the MSW handlers in
`src/mocks/` with contract-shaped data (no token needed).

## Check, test, build

```bash
npm run check    # tsc, no output
npm test         # vitest
npm run build    # into ../packages/zephyr/src/zephyr/app/static/
```

All three run in CI. The build goes into the Python package's `static/`, which the
server serves and the release wheel ships. It is gitignored: never commit it. Without
it, the server answers every page with "front end not built". `npm run build:mock`
builds the mock-served app into `dist-mock/` instead. The documentation's screenshots
come from the real server only (`scripts/docs_screenshots.py`).

## Layout of `src/`

```text
main.tsx, index.css     entry point; theme tokens as CSS variables
store.ts                Zustand: session, project, current set and step (both paths), jobs
stores/                 the Train path's state: lists.ts (open list), labels.ts, train.ts;
                        tour.ts (the guided tours)
tours/                  the tours' text per screen, the shortcuts sheet's lines
lib/types.ts            the API contract's types, verbatim from PLAN.md
lib/api.ts              one typed function per route; the token; ApiError
lib/api/                the Train path's routes: lists.ts, labels.ts, train.ts
lib/trainNav.ts         the Train steps' marks and enabling, path switch, Welcome entry
lib/                    jobs, paths, project, trace view maths, formatting
screens/                Welcome, Videos (SetVideos: a set's videos), Snout, Review (the
                        Breathing step)
screens/train/          Videos, Snout, Labels, Split, Run (Train), Results
components/train-lists/ the Train Videos and Snout screens' parts
components/labels/      the Labels screen's parts
components/train/       the Split, Train and Results screens' parts
components/shell/       AppShell, MenuBar, StepRail, StatusBar, LogDrawer, Bar, SidePanel
components/tour/        Tour (spotlight and popover), TourHost, ShortcutsSheet
components/             the Measure screens' parts and what both paths share:
                        FileBrowser, ConfirmDialog, ListEditor, TomlEditor, Tracks,
                        Player, SeekBar, WindowSize, CropView, QualityPanel, ...
components/ui/          shadcn/ui primitives
mocks/                  the mock server (MSW) and its synthetic data
test/setup.ts           vitest setup
```

Tests sit beside what they test (`*.test.ts`, `*.test.tsx`).

`lib/types.ts` and the contract in `PLAN.md` change together, with the server.

## Tours

Each screen has a guided tour: `src/tours/start.ts`, `measure.ts` and `train.ts` hold
the text, one list of stops per screen, each pointing at a `data-tour="…"` attribute
(or a component's `tour` prop) on an existing element; a stop not on screen is
skipped. `components/tour/` draws them (`Tour`, `TourHost`, `ShortcutsSheet`);
`stores/tour.ts` keeps what the server stores (`GET`/`PUT /api/settings/tours`, in the
user's `app.json`). `src/tours/anchors.test.ts` fails when a stop names an anchor no
element carries. The `?` sheet's lines are `src/tours/shortcuts.ts`: a key added to a
screen goes there too.

To see the tours again: **Help > Restart all tours**, or (mock) reload `npm run
dev:mock`, which starts at a first launch. Against a real server, delete the `"tours"`
key of `%APPDATA%\zephyr\app.json` (`~/.config/zephyr/app.json` elsewhere).

# app: the front end of `zephyr app`

A React single-page app, served by the Python server `zephyr.app`
(`packages/zephyr/src/zephyr/app/`). The user's guide is
`docs/reference/web-app.md`; the design, the API contract and the plan are in
[`PLAN.md`](PLAN.md); the approved look is `design/shell-v3.html`.

React 19, TypeScript, Vite, Tailwind v4, shadcn/ui (Radix), Zustand, uPlot, vitest.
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
builds the mock-served app into `dist-mock/` instead (for screenshots).

## Layout of `src/`

```text
main.tsx, index.css     entry point; theme tokens as CSS variables
store.ts                Zustand: session, project, current set and step (both paths), jobs
stores/                 the Train path's state: lists.ts (open list), labels.ts, train.ts
lib/types.ts            the API contract's types, verbatim from PLAN.md
lib/api.ts              one typed function per route; the token; ApiError
lib/api/                the Train path's routes: lists.ts, labels.ts, train.ts
lib/trainNav.ts         the Train steps' marks and enabling, path switch, Welcome entry
lib/                    jobs, paths, project, trace view maths, formatting
screens/                Welcome, Videos, Snout, Review (the Breathing step)
screens/train/          Videos, Snout, Labels, Split, Run (Train), Results
components/train-lists/ the Train Videos and Snout screens' parts
components/labels/      the Labels screen's parts
components/train/       the Split, Train and Results screens' parts
components/shell/       AppShell, MenuBar, StepRail, StatusBar
components/             FileBrowser, ConfirmDialog, JobLog, TraceView, SeekBar,
                        CropView, QualityPanel, MeasureRows, ReliabilityPlot,
                        CheckpointPicker
components/ui/          shadcn/ui primitives
mocks/                  the mock server (MSW) and its synthetic data
test/setup.ts           vitest setup
```

Tests sit beside what they test (`*.test.ts`, `*.test.tsx`).

`lib/types.ts` and the contract in `PLAN.md` change together, with the server.

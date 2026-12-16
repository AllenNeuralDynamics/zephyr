// MSW handlers for every route of the API contract, on made-up in-memory state.
// Enabled in the browser by `VITE_MOCK=1` (`npm run dev:mock`); reused by the tests.
import { http, HttpResponse, type PathParams, sse } from "msw";
import type { FileEntry, Job, MeasureSet, ProjectInfo, Quality, Trace, VideoRow, Windows } from "@/lib/types";
import { HOME, makeJob, makeProject, makeSession, makeSet, makeTree, type Node } from "./data";

const API = "*/api";

type JobListener = { log: (line: string) => void; progress: (p: number | null) => void; state: (job: Job) => void };

class MockJob {
  job: Job;
  lines: string[] = [];
  listeners = new Set<JobListener>();
  timer: ReturnType<typeof setInterval> | undefined;

  constructor(job: Job) {
    this.job = job;
  }

  emitLog(line: string) {
    this.lines.push(line);
    for (const l of this.listeners) l.log(line);
  }

  set(patch: Partial<Job>) {
    this.job = { ...this.job, ...patch };
    if ("progress" in patch) for (const l of this.listeners) l.progress(this.job.progress);
    if ("state" in patch) for (const l of this.listeners) l.state(this.job);
  }

  /** Run for `steps` ticks of `ms`, printing progress; fail at `failAt` when given. */
  run(steps: number, ms: number, failAt?: number, onDone?: () => void) {
    let i = 0;
    this.set({ state: "running" });
    this.emitLog(`$ ${this.job.command_line}`);
    this.timer = setInterval(() => {
      i += 1;
      if (failAt !== undefined && i >= failAt) {
        this.emitLog("Traceback (most recent call last):");
        this.emitLog('  File "zephyr/predict.py", line 212, in main');
        this.emitLog("RuntimeError: CUDA out of memory. Tried to allocate 1.20 GiB");
        clearInterval(this.timer);
        this.set({ state: "failed", returncode: 1 });
        return;
      }
      const p = Math.min(1, i / steps);
      this.emitLog(`${this.job.label.replace(/…$/, "")} ${Math.round(p * 100)}%`);
      this.set({ progress: p });
      if (i >= steps) {
        clearInterval(this.timer);
        this.set({ state: "done", returncode: 0 });
        onDone?.();
      }
    }, ms);
  }

  cancel() {
    clearInterval(this.timer);
    if (this.job.state === "running" || this.job.state === "queued") {
      this.emitLog("Stopped");
      this.set({ state: "cancelled", returncode: -15 });
    }
  }
}

const err = (status: number, detail: string, extra: Record<string, unknown> = {}) =>
  HttpResponse.json({ detail, ...extra }, { status });

function badPath(path: string | null): string | null {
  if (path === null) return null;
  if (!path.startsWith("/") && !/^[A-Za-z]:\//.test(path)) return "Paths must be absolute";
  if (path.split("/").includes("..")) return "Paths cannot contain ..";
  return null;
}

/** The mock's whole state; `createHandlers` closes over one. */
export class MockState {
  token = "mock";
  tree = makeTree();
  projects = new Map<string, ProjectInfo>([
    [`${HOME}/projects/df-side-camera`, makeProject(`${HOME}/projects/df-side-camera`, "df-side-camera", true)],
    [`${HOME}/projects/mouse-breathing`, makeProject(`${HOME}/projects/mouse-breathing`, "mouse-breathing", false)],
  ]);
  project: ProjectInfo | null = null;
  sets = new Map<string, MeasureSet>();
  jobs: MockJob[] = [];
  seq = 0;

  node(path: string): Node | null {
    let at: Node | undefined = this.tree;
    for (const part of path.split("/").filter(Boolean)) at = at?.children?.[part];
    return at ?? null;
  }

  mkdir(path: string) {
    let at = this.tree;
    for (const part of path.split("/").filter(Boolean)) {
      at.children ??= {};
      at = at.children[part] ??= { kind: "dir", children: {} };
    }
  }

  startJob(label: string, command: string, args: string, opts: { steps?: number; ms?: number; failAt?: number; onDone?: () => void } = {}) {
    const job = new MockJob(makeJob(`j${++this.seq}`, label, command, args));
    this.jobs.unshift(job);
    job.run(opts.steps ?? 20, opts.ms ?? 400, opts.failAt, opts.onDone);
    return job;
  }

  set(name: string): MeasureSet | null {
    if (!this.project) return null;
    if (!this.sets.has(name) && this.project.sets.some((s) => s.name === name)) this.sets.set(name, makeSet(this.project));
    return this.sets.get(name) ?? null;
  }

  summarise(set: MeasureSet) {
    if (!this.project) return;
    const summary = {
      name: set.name,
      videos: set.videos.length,
      placed: set.videos.filter((v) => v.placed).length,
      predicted: set.videos.filter((v) => v.predicted).length,
    };
    const others = this.project.sets.filter((s) => s.name !== set.name);
    this.project = { ...this.project, sets: [...others, summary] };
    this.projects.set(this.project.root, this.project);
  }
}

/** A small gray PNG with a bright blob (frames and crops). */
async function png(w: number, h: number, seed: number): Promise<ArrayBuffer | null> {
  if (typeof OffscreenCanvas === "undefined") return null;
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext("2d");
  if (!g) return null;
  const grad = g.createRadialGradient(w * (0.6 + 0.05 * (seed % 3)), h * 0.6, 0, w * 0.6, h * 0.6, Math.max(w, h) * 0.7);
  grad.addColorStop(0, "#cfd4d5");
  grad.addColorStop(0.2, "#9aa2a4");
  grad.addColorStop(0.5, "#4a5355");
  grad.addColorStop(1, "#11181a");
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);
  return (await c.convertToBlob({ type: "image/png" })).arrayBuffer();
}

function trace(t0: number, t1: number, px: number, duration: number, stem: string): Trace {
  const seed = [...stem].reduce((a, c) => a + c.charCodeAt(0), 0);
  const n = Math.max(1, Math.min(px, Math.round((t1 - t0) * 100)));
  const dt = (t1 - t0) / n;
  const t: number[] = [];
  const lo: number[] = [];
  const hi: number[] = [];
  const onset: number[] = [];
  const f = (x: number) => 4 + 2 * Math.sin(x / 23 + seed);
  for (let i = 0; i < n; i++) {
    const a = t0 + i * dt;
    const ph = 2 * Math.PI * f(a) * a;
    const y = Math.sin(ph) + 0.3 * Math.sin(2 * ph + 0.6);
    const spread = dt > 0.02 ? 1.2 : 0.02;
    t.push(a + dt / 2);
    lo.push(y - spread);
    hi.push(y + spread);
    onset.push(Math.max(0, Math.cos(ph)) ** 8);
  }
  const inhales: number[] = [];
  for (let s = Math.max(0, t0); s < t1; s += 1 / f(s)) inhales.push(s);
  return { origin: 0, duration, t, lo, hi, onset, inhales, threshold: 0.5 };
}

const QUALITY: Quality = {
  has_reference: true,
  split: true,
  good_f1: 0.8,
  measures: [
    { name: "peak_confidence", label: "Peak confidence" },
    { name: "inhale_spread", label: "Inhale timing spread" },
    { name: "flat_breaths", label: "Flat breaths" },
    { name: "rate_jumps", label: "Rate jumps" },
  ],
  rows: {},
  calibration: {
    precision: 0.88,
    ece_raw: 0.07,
    ece: 0.03,
    events: 5210,
    reliability: [0.15, 0.3, 0.45, 0.6, 0.75, 0.9].map((p, i) => ({ predicted: p, observed: p - 0.02, n: 40 * (i + 1) })),
  },
};
for (const m of QUALITY.measures) {
  QUALITY.rows[m.name] = [
    { label: "Network right", kind: "good", stem: null, spread: [0.55, 0.72, 0.82, 0.9, 0.97], n: 812 },
    { label: "Wrong", kind: "poor", stem: null, spread: [0.12, 0.3, 0.45, 0.6, 0.8], n: 97 },
    { label: "This video", kind: "video", stem: "808728_span1", spread: [0.6, 0.76, 0.84, 0.9, 0.96], n: 30 },
  ];
}

export function createHandlers(state = new MockState()) {
  const authed = (request: Request) => {
    const url = new URL(request.url);
    const header = request.headers.get("authorization");
    return header === `Bearer ${state.token}` || url.searchParams.get("token") === state.token;
  };
  type Args = { request: Request; params: PathParams };
  const guard = (fn: (args: Args) => Response | Promise<Response>) => (args: Args) =>
    authed(args.request) ? fn(args) : err(401, "Open the link zephyr app printed");

  const needSet = (name: string) => state.set(name) ?? null;
  const row = (set: MeasureSet, key: string) => set.videos.find((v) => v.key === key) ?? null;

  const jobEventsHandler = () =>
    sse<{ log: string; progress: string; state: string }>(`${API}/jobs/:id/events`, ({ request, params, client }) => {
      if (!authed(request)) {
        client.error();
        return;
      }
      const job = state.jobs.find((j) => j.job.id === params.id);
      if (!job) {
        client.close();
        return;
      }
      const send = (event: "log" | "progress" | "state", data: unknown) => client.send({ event, data: JSON.stringify(data) });
      const finished = () => ["done", "failed", "cancelled"].includes(job.job.state);
      const listener: JobListener = {
        log: (line) => send("log", { line }),
        progress: (progress) => send("progress", { progress }),
        state: (j) => {
          send("state", j);
          if (finished()) {
            job.listeners.delete(listener);
            setTimeout(() => client.close(), 0);
          }
        },
      };
      // As the server: replay the log so far, then the current state.
      for (const line of job.lines) send("log", { line });
      send("state", job.job);
      if (finished()) {
        setTimeout(() => client.close(), 0);
        return;
      }
      job.listeners.add(listener);
    });

  return [
    http.get(`${API}/session`, guard(() => HttpResponse.json(makeSession(state.project)))),

    http.get(
      `${API}/files`,
      guard(({ request }) => {
        const path = new URL(request.url).searchParams.get("path");
        const bad = badPath(path);
        if (bad) return err(400, bad);
        const at = (path ?? HOME).replace(/\/+$/, "") || "/";
        const node = state.node(at);
        if (!node || node.kind !== "dir") return err(404, `No folder ${at}`);
        const parentPath = at === "/" ? null : at.slice(0, at.lastIndexOf("/")) || "/";
        const collator = new Intl.Collator(undefined, { numeric: true });
        const entries: FileEntry[] = Object.entries(node.children ?? {})
          .filter(([name]) => !name.startsWith("."))
          .map(([name, n]) => ({ name, path: `${at === "/" ? "" : at}/${name}`, kind: n.kind, size: n.kind === "dir" ? null : (n.size ?? null) }))
          .sort((a, b) => (a.kind === "dir") !== (b.kind === "dir") ? (a.kind === "dir" ? -1 : 1) : collator.compare(a.name, b.name));
        return HttpResponse.json({ path: at, parent: parentPath, entries });
      }),
    ),

    http.post(
      `${API}/project/open`,
      guard(async ({ request }) => {
        const body = (await request.json()) as { path: string; create?: boolean };
        const bad = badPath(body.path);
        if (bad) return err(400, bad);
        let project = state.projects.get(body.path);
        if (!project) {
          if (!body.create) return err(409, `${body.path} is not a zephyr project`, { reason: "not_a_project" });
          state.mkdir(`${body.path}/experiments`);
          project = makeProject(body.path, body.path.split("/").filter(Boolean).at(-1) ?? body.path, false);
          state.projects.set(body.path, project);
        }
        state.project = project;
        return HttpResponse.json(project);
      }),
    ),

    http.get(`${API}/jobs`, guard(() => HttpResponse.json(state.jobs.map((j) => j.job)))),

    http.get(
      `${API}/jobs/:id/log`,
      guard(({ request, params }) => {
        const job = state.jobs.find((j) => j.job.id === params.id);
        if (!job) return err(404, "No such job");
        const start = Number(new URL(request.url).searchParams.get("start") ?? 0);
        return HttpResponse.json({ lines: job.lines.slice(start), next: job.lines.length });
      }),
    ),

    // MSW can only build an SSE handler where EventSource exists (not in jsdom).
    ...(typeof EventSource === "undefined" ? [] : [jobEventsHandler()]),

    http.post(
      `${API}/jobs/:id/cancel`,
      guard(({ params }) => {
        const job = state.jobs.find((j) => j.job.id === params.id);
        if (!job) return err(404, "No such job");
        job.cancel();
        return HttpResponse.json(job.job);
      }),
    ),

    http.post(
      `${API}/measure/preview`,
      guard(async ({ request }) => {
        const { folder } = (await request.json()) as { folder: string; glob?: string };
        const bad = badPath(folder);
        if (bad) return err(400, bad);
        const node = state.node(folder);
        if (!node?.children) return err(404, `No folder ${folder}`);
        const names = Object.keys(node.children);
        const videos = names
          .filter((n) => n.endsWith(".mp4"))
          .map((n) => ({ path: `${folder}/${n}`, name: n, has_timestamps: names.includes(n.replace(/\.mp4$/, "_timestamps.csv")) }));
        return HttpResponse.json({ videos });
      }),
    ),

    http.post(
      `${API}/measure/sets`,
      guard(async ({ request }) => {
        const body = (await request.json()) as { name: string; replace?: boolean };
        if (!state.project) return err(400, "No project open");
        if (!/^[A-Za-z0-9._-]{1,64}$/.test(body.name)) return err(400, "Invalid set name");
        if (state.project.sets.some((s) => s.name === body.name) && !body.replace)
          return err(409, `Set ${body.name} exists`, { reason: "set_exists" });
        const project = state.project;
        const job = state.startJob("Reading videos…", "clips", `scan --checkpoint best.pt --out predictions/${body.name}`, {
          steps: 6,
          ms: 300,
          onDone: () => {
            const set = { ...makeSet(project), name: body.name };
            set.videos = set.videos.map((v) => ({ ...v, placed: false, by: null, score: null, box: null }));
            state.sets.set(body.name, set);
            state.summarise(set);
          },
        });
        return HttpResponse.json({ job: job.job });
      }),
    ),

    http.get(
      `${API}/measure/sets/:name`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        return set ? HttpResponse.json(set) : err(404, "No such set");
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/frames/:file`,
      guard(async ({ params }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const i = set.videos.findIndex((v) => `${v.key}.png` === params.file);
        if (i < 0) return err(404, "No such video");
        const body = await png(set.frame[0], set.frame[1], i);
        return body ? HttpResponse.arrayBuffer(body, { headers: { "Content-Type": "image/png" } }) : err(404, "No canvas");
      }),
    ),

    http.put(
      `${API}/measure/sets/:name/boxes/:key`,
      guard(async ({ params, request }) => {
        const set = needSet(String(params.name));
        const v = set && row(set, String(params.key));
        if (!set || !v) return err(404, "No such video");
        const { cx, cy } = (await request.json()) as { cx: number; cy: number };
        const s = set.box_size;
        const x = Math.round(Math.min(Math.max(cx - s / 2, 0), set.frame[0] - s));
        const y = Math.round(Math.min(Math.max(cy - s / 2, 0), set.frame[1] - s));
        Object.assign(v, { placed: true, by: "user", score: null, box: [x, y, s, s] } satisfies Partial<VideoRow>);
        state.summarise(set);
        return HttpResponse.json(v);
      }),
    ),

    http.delete(
      `${API}/measure/sets/:name/boxes/:key`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        const v = set && row(set, String(params.key));
        if (!set || !v) return err(404, "No such video");
        Object.assign(v, { placed: false, by: null, score: null, box: null } satisfies Partial<VideoRow>);
        state.summarise(set);
        return HttpResponse.json(v);
      }),
    ),

    http.post(
      `${API}/measure/sets/:name/boxes/auto`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const ref = set.videos.find((v) => v.placed)?.box;
        if (!ref) return err(400, "Place at least one crop first");
        for (const v of set.videos) {
          if (!v.placed) Object.assign(v, { placed: true, by: "auto", score: 0.7 + Math.random() * 0.25, box: [...ref] });
        }
        state.summarise(set);
        return HttpResponse.json(set);
      }),
    ),

    http.post(
      `${API}/measure/sets/:name/predict`,
      guard(async ({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const body = (await request.json().catch(() => ({}))) as { keep_frames?: boolean; restart?: boolean; confirm_cache?: boolean };
        if (set.videos.some((v) => v.predicted) && body.restart === undefined)
          return err(409, "This set already has predictions", { reason: "predictions_exist" });
        if ((body.keep_frames ?? true) && !body.confirm_cache)
          return err(409, "Keeping frames needs space", { reason: "cache_space", need_bytes: 1.2e9, free_bytes: 212e9 });
        const job = state.startJob(`Predicting ${set.videos.length} videos…`, "predict", `--out predictions/${set.name} --keep-frames`, {
          steps: 25,
          ms: 400,
          onDone: () => {
            for (const v of set.videos) Object.assign(v, { predicted: true, has_qc: true });
            state.summarise(set);
          },
        });
        return HttpResponse.json({ job: job.job });
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/trace`,
      guard(({ params, request }) => {
        const q = new URL(request.url).searchParams;
        const duration = 300;
        const t0 = Math.max(0, Number(q.get("t0") ?? 0));
        const t1 = Math.min(duration, Number(q.get("t1") ?? duration));
        const px = Number(q.get("px") ?? 1200);
        return HttpResponse.json(trace(t0, t1, px, duration, String(params.stem)));
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/crop`,
      guard(async ({ params }) => {
        const body = await png(96, 96, String(params.stem).length);
        return body ? HttpResponse.arrayBuffer(body, { headers: { "Content-Type": "image/png" } }) : err(404, "Not cached");
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/quality`,
      guard(({ request }) => {
        const g = new URL(request.url).searchParams.get("good_f1");
        return HttpResponse.json({ ...QUALITY, good_f1: g ? Number(g) : QUALITY.good_f1 });
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/windows`,
      guard(() => {
        const windows: Windows["windows"] = Array.from({ length: 30 }, (_, i) => {
          const outside = i === 12 || i === 21;
          return { start: i * 10, end: i * 10 + 10, value: outside ? 0.3 : 0.85, percentile: outside ? 4 : 55, outside };
        });
        return HttpResponse.json({ good_range: [0.6, 0.98], windows } satisfies Windows);
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/export.zip`,
      guard(() => new HttpResponse(new Uint8Array([0x50, 0x4b, 0x05, 0x06, ...new Array(18).fill(0)]), { headers: { "Content-Type": "application/zip" } })),
    ),
  ];
}

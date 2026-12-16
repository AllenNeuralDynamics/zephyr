// The Train path's ask-first calls: each `409` becomes a question that says plainly what
// happens, and the call is repeated with the field the answer confirms (PLAN.md: the
// server answers with a reason, the UI asks, then repeats the call).
import { confirm } from "@/components/ConfirmDialog";
import { ApiError } from "@/lib/api";
import { evaluateRun, preprocess, startRun, type Evaluate, type StartRun } from "@/lib/api/train";
import { formatCount } from "@/lib/format";
import { formatBytes } from "@/lib/paths";
import type { CacheSpaceAsk, JobStarted, RescoreAsk, RunsExistAsk, RunStarted } from "@/lib/types";

const plural = (n: number, one: string, many = `${one}s`) => `${formatCount(n)} ${n === 1 ? one : many}`;

/** "4 clips to cut (1 cached)", for the cache question and the Train summary. */
export function cacheText(need: CacheSpaceAsk): string {
  const parts = [`${plural(need.todo, "clip")} to cut`];
  if (need.cached) parts.push(`${formatCount(need.cached)} cached`);
  if (need.unknown) parts.push(`${formatCount(need.unknown)} not measured`);
  return parts.join(", ");
}

/** " (1 cached already, 2 not measured)" or "". */
function cacheExtra(need: CacheSpaceAsk): string {
  const parts = [];
  if (need.cached) parts.push(`${formatCount(need.cached)} cached already`);
  if (need.unknown) parts.push(`${formatCount(need.unknown)} not measured`);
  return parts.length ? ` (${parts.join(", ")})` : "";
}

/** Fill the cache? (`409 cache_space`) */
export async function askCache(body: Partial<CacheSpaceAsk>): Promise<boolean> {
  const need = body as CacheSpaceAsk;
  const answer = await confirm({
    title: `Cutting the frames takes ${formatBytes(Number(need.need_bytes))}; ${formatBytes(Number(need.free_bytes))} free`,
    detail: `The frames of ${plural(need.todo, "clip")} are cut into the project's cache first${cacheExtra(need)}.`,
    confirmLabel: "Continue",
  });
  return answer === "confirm";
}

/** "seed 1 (40 of 40 epochs, scored), seed 2 (12 of 40 epochs)" */
function runList(runs: { label: string; status: string }[]): string {
  const shown = runs.slice(0, 4).map((r) => (r.status ? `${r.label} (${r.status})` : r.label));
  return shown.join("; ") + (runs.length > 4 ? `; and ${runs.length - 4} more` : "");
}

export type Mode = StartRun["mode"];

/** The server's message of a refusal (`runs_outside`, `no_checkpoint`…), else *fallback*. */
export function asksFailed(e: unknown, fallback: string): string {
  return e instanceof ApiError ? e.detail : fallback;
}

/**
 * Smoke test, Run or Resume, answering each ask with the user: `runs_exist` (delete and
 * train again, or Resume instead for Run), `rescore` (resume scores finished runs again),
 * `cache_space`. Null when the user said no.
 */
export async function startTraining(body: StartRun): Promise<RunStarted | null> {
  let call: StartRun = { ...body };
  for (let asked = 0; ; asked++) {
    try {
      return await startRun(call);
    } catch (e) {
      if (!(e instanceof ApiError && e.status === 409) || asked > 4) throw e;
      if (e.reason === "runs_exist") {
        const ask = e.body as unknown as RunsExistAsk;
        const runs = ask.runs ?? [];
        const smoke = call.mode === "smoke";
        const answer = await confirm({
          title: smoke
            ? `Delete the smoke ${runs.length === 1 ? "run" : "runs"} and test again?`
            : `Delete ${plural(runs.length, "run")} and train from scratch?`,
          detail: `Their checkpoints, history and scores go: ${runList(runs)}.`,
          confirmLabel: smoke ? "Delete and test" : "Delete and train",
          alternativeLabel: smoke ? undefined : "Resume instead",
          danger: true,
        });
        if (answer === "alternative") call = { ...call, mode: "resume", restart: false };
        else if (answer === "confirm") call = { ...call, restart: true };
        else return null;
      } else if (e.reason === "rescore") {
        const ask = e.body as unknown as RescoreAsk;
        const runs = ask.runs ?? [];
        const answer = await confirm({
          title: `Resuming also scores ${plural(runs.length, "finished run")} again`,
          detail: `Their evaluation.json is replaced: ${runs.slice(0, 4).join("; ")}${runs.length > 4 ? "…" : ""}.`,
          confirmLabel: "Resume and score again",
        });
        if (answer !== "confirm") return null;
        call = { ...call, rescore: true };
      } else if (e.reason === "cache_space") {
        if (!(await askCache(e.body as Partial<CacheSpaceAsk>))) return null;
        call = { ...call, confirm_cache: true };
      } else throw e;
    }
  }
}

/** Preprocess the experiment's lists, asking about the cache first. Null when the user said no. */
export async function startPreprocess(experiment: string): Promise<JobStarted | null> {
  try {
    return await preprocess({ experiment });
  } catch (e) {
    if (!(e instanceof ApiError && e.status === 409 && e.reason === "cache_space")) throw e;
    if (!(await askCache(e.body as Partial<CacheSpaceAsk>))) return null;
    return preprocess({ experiment, confirm_cache: true });
  }
}

/** Score a run on its test groups or on another list, asking before scores are replaced or the cache filled. */
export async function startScoring(id: string, body: Evaluate = {}): Promise<JobStarted | null> {
  let call: Evaluate = { ...body };
  for (let asked = 0; ; asked++) {
    try {
      return await evaluateRun(id, call);
    } catch (e) {
      if (!(e instanceof ApiError && e.status === 409) || asked > 3) throw e;
      if (e.reason === "rescore") {
        const file = (e.body as unknown as RescoreAsk).file ?? "";
        const answer = await confirm({
          title: "Replace the scores?",
          detail: `${file.split("/").slice(-2).join("/")} is written again from best.pt.`,
          confirmLabel: "Score again",
        });
        if (answer !== "confirm") return null;
        call = { ...call, rescore: true };
      } else if (e.reason === "cache_space") {
        if (!(await askCache(e.body as Partial<CacheSpaceAsk>))) return null;
        call = { ...call, confirm_cache: true };
      } else throw e;
    }
  }
}

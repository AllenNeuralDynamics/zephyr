// The Train path's Train step: choose an experiment, see what will run (folds × seeds,
// the machine, what the cache still needs), then Smoke test, Run or Resume; Preprocess
// alone when wanted. Every ask is a dialog that says what happens. While it trains: the
// run's curves and status from its event stream, the snippets, Cancel and the log. The
// runs come from the server, so reopening the page mid-run shows it still training.
import { useEffect, useMemo, useState } from "react";
import { cacheText, startPreprocess, startTraining, type Mode } from "@/components/train/asks";
import { Curves } from "@/components/train/Curves";
import { shapeText } from "@/components/train/ExperimentList";
import { Select } from "@/components/train/Field";
import { progressOf, progressText } from "@/components/train/progress";
import { RunList, shortLabel } from "@/components/train/RunList";
import { RunOptions } from "@/components/train/RunOptions";
import { Snippets } from "@/components/train/Snippets";
import { useRunFollow } from "@/components/train/useRunFollow";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { errorText, cancelJob, jobEvents } from "@/lib/api";
import { getCacheNeed, getRuns, getSnippets } from "@/lib/api/train";
import { followJob } from "@/lib/jobs";
import { formatBytes } from "@/lib/paths";
import type { CacheNeed, ExperimentSummary, Job, RunSummary, Snippet } from "@/lib/types";
import { cn } from "@/lib/utils";
import { isFinished, useApp } from "@/store";
import { currentExperiment, loadTrain, useTrain } from "@/stores/train";

/** The labels the server gives the jobs it starts for *experiment* (`app/train.py`). */
const jobLabels = (experiment: string) => [
  `Smoke run of ${experiment}`,
  `Training ${experiment}`,
  `Resuming ${experiment}`,
  `Preprocessing the clips of ${experiment}`,
];

/** The newest job of *experiment* still queued or running, if any. */
function trainJob(jobs: Job[], experiment: string | null): Job | null {
  if (!experiment) return null;
  const labels = jobLabels(experiment);
  return jobs.find((j) => !isFinished(j) && labels.includes(j.label)) ?? null;
}

/** The run to show: the one pinned, else the one training, else waiting, else the first real one. */
function shownRun(runs: RunSummary[], pinned: string | null): RunSummary | null {
  return (
    runs.find((r) => r.id === pinned) ??
    runs.find((r) => r.running) ??
    runs.find((r) => r.queued) ??
    runs.find((r) => !r.smoke) ??
    runs[0] ??
    null
  );
}

/** "cuda (default)" from the experiment's machine and the server's GPU. */
function deviceText(e: ExperimentSummary, cuda: boolean, override: string): string {
  if (override) return `${override} (this run)`;
  return e.machine?.device ?? `${cuda ? "cuda" : "cpu"} (default)`;
}

export function Run() {
  const experiments = useTrain((s) => s.experiments);
  const chosen = useTrain((s) => s.experiment);
  const allRuns = useTrain((s) => s.runs);
  const pinned = useTrain((s) => s.pinned);
  const options = useTrain((s) => s.options);
  const jobs = useApp((s) => s.jobs);
  const cuda = useApp((s) => s.session?.cuda ?? false);
  const experiment = currentExperiment({ experiments, experiment: chosen });
  const name = experiment?.name ?? null;
  const runs = useMemo(() => (allRuns ?? []).filter((r) => r.experiment === name), [allRuns, name]);
  const run = shownRun(runs, pinned);
  const { rows, status } = useRunFollow(run);
  const job = trainJob(jobs, name);
  const active = !!job || runs.some((r) => r.running || r.queued);
  const [cache, setCache] = useState<CacheNeed | null>(null);
  const [busy, setBusy] = useState<null | Mode | "preprocess" | "cancel">(null);
  const [tab, setTab] = useState<"curves" | "snippets">("curves");
  const [snippets, setSnippets] = useState<Snippet[]>([]);

  useEffect(() => {
    if (experiments === null) void loadTrain();
  }, [experiments]);

  // What the cache still needs, read again when a job ends (it may have filled it).
  const jobDone = job === null;
  useEffect(() => {
    if (!name || experiment?.error) return setCache(null);
    let live = true;
    getCacheNeed(name)
      .then((c) => live && setCache(c))
      .catch(() => live && setCache(null));
    return () => {
      live = false;
    };
  }, [name, experiment?.error, jobDone]);

  // The runs again every 2 s while one trains or waits: the next seed starts, or it ends.
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => {
      void getRuns()
        .then((r) => useTrain.setState({ runs: r }))
        .catch(() => undefined);
    }, 2000);
    return () => clearInterval(timer);
  }, [active]);

  // The training job's snippets: those printed so far, then live.
  const runJobId = job && job.label !== `Preprocessing the clips of ${name}` ? job.id : null;
  useEffect(() => {
    if (!runJobId) return;
    let live = true;
    void getSnippets(runJobId)
      .then((s) => live && setSnippets(s.snippets))
      .catch(() => undefined);
    const stop =
      typeof EventSource === "undefined"
        ? () => undefined
        : jobEvents(runJobId, { snippets: (s) => live && setSnippets((all) => [...all.slice(-49), s]) });
    return () => {
      live = false;
      stop();
    };
  }, [runJobId]);

  const start = async (mode: Mode) => {
    if (!name || busy) return;
    setBusy(mode);
    try {
      const started = await startTraining({
        experiment: name,
        mode,
        snippets: options.snippets ? { clips: options.clips, seconds: options.seconds } : null,
        ...(options.device ? { device: options.device } : {}),
        ...(options.amp ? { amp: options.amp } : {}),
      });
      if (!started) return;
      setSnippets([]);
      followJob(started.job);
      useApp.getState().showJob(started.job.id);
      useTrain.setState({ pinned: null });
      setTab("curves");
      useTrain.setState({ runs: await getRuns() });
    } catch (e) {
      useApp.getState().setNotice(errorText(e, "Could not start the run"));
    } finally {
      setBusy(null);
    }
  };

  const preprocessOnly = async () => {
    if (!name || busy) return;
    setBusy("preprocess");
    try {
      const started = await startPreprocess(name);
      if (!started) return;
      followJob(started.job);
      useApp.getState().showJobLog(started.job.id);
    } catch (e) {
      useApp.getState().setNotice(errorText(e, "Could not preprocess"));
    } finally {
      setBusy(null);
    }
  };

  const cancel = async () => {
    // Only a cancel already sent holds it: a start still refreshing the runs must
    // not swallow the click (Cancel shows as soon as the job does).
    if (!job || busy === "cancel") return;
    setBusy("cancel");
    try {
      useApp.getState().upsertJob(await cancelJob(job.id));
    } catch (e) {
      useApp.getState().setNotice(errorText(e, "Could not cancel"));
    } finally {
      setBusy(null);
    }
  };

  if (experiments !== null && !experiment)
    return (
      <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
        <Bar>
          <BarTitle>Train</BarTitle>
        </Bar>
        <div className="chrome grid place-items-center content-center gap-3 text-dim">
          No experiment yet
          <Button onClick={() => useApp.getState().go("split")}>Split the sessions</Button>
        </div>
      </section>
    );

  const stopped = runs.some((r) => !r.smoke && r.stopped);
  const blocked = !experiment || !!experiment.error || !experiment.inside;
  const why = !experiment
    ? null
    : experiment.error
      ? "It does not load: edit it as text on Split"
      : !experiment.inside
        ? "It trains outside the project's runs/: run it from a terminal"
        : null;
  const progress = progressOf(rows, status);
  const fold = experiment?.folds[0];

  return (
    <section className="grid h-full min-h-0 grid-rows-[42px_30px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Train</BarTitle>
        <div className="w-[220px] min-w-0" data-tour="run-experiment">
          <Select
            label="Experiment"
            value={name ?? ""}
            onChange={(v) => useTrain.setState({ experiment: v, pinned: null })}
            options={(experiments ?? []).map((e) => ({ value: e.name, label: e.name }))}
          />
        </div>
        <span className="flex-1" />
        {job ? (
          <>
            <span className="min-w-0 truncate text-[11.5px] text-dim" title={job.command_line}>
              {job.state === "queued" ? "Waiting for another job" : job.label}
            </span>
            <Button variant="ghost" onClick={() => useApp.getState().showJobLog(job.id)} title="The job's output">
              Log
            </Button>
            <Button variant="danger" disabled={busy === "cancel"} onClick={() => void cancel()} title="Stop it; Resume continues from its last epoch">
              {busy === "cancel" ? "Cancelling…" : "Cancel"}
            </Button>
          </>
        ) : (
          <>
            <RunOptions />
            <Button
              variant="ghost"
              disabled={blocked || !!busy}
              onClick={() => void preprocessOnly()}
              title="Cut every clip into the cache now (a run does it first anyway)"
            >
              {busy === "preprocess" ? "Starting…" : "Preprocess"}
            </Button>
            {stopped && (
              <Button disabled={blocked || !!busy} onClick={() => void start("resume")} title="Continue the stopped runs from their last epoch">
                Resume
              </Button>
            )}
            <Tooltip content={why} side="bottom">
              <span tabIndex={blocked && why ? 0 : undefined} className="flex gap-2.5" data-tour="run-start">
                <Button
                  disabled={blocked || !!busy}
                  onClick={() => void start("smoke")}
                  title="Two steps from scratch, into its smoke/ folder: checks it runs end to end"
                >
                  {busy === "smoke" ? "Starting…" : "Smoke test"}
                </Button>
                <Button variant="primary" disabled={blocked || !!busy} onClick={() => void start("run")}>
                  {busy === "run" ? "Starting…" : "Run"}
                </Button>
              </span>
            </Tooltip>
          </>
        )}
      </Bar>
      <div
        aria-label="What will run"
        data-tour="run-plan"
        className="chrome flex min-w-0 items-center gap-2 overflow-hidden border-b border-line px-3 text-[11.5px] whitespace-nowrap text-dim"
      >
        {experiment && !experiment.error && fold ? (
          <>
            <span className="text-text">{shapeText(experiment)}</span>
            <Dot />
            <span className="mono">
              {fold.epochs} epochs × {fold.steps_per_epoch} steps
            </span>
            <Dot />
            <span>{deviceText(experiment, cuda, options.device)}</span>
            {(options.amp || experiment.machine?.amp) && (
              <>
                <Dot />
                <span>{options.amp || experiment.machine?.amp}</span>
              </>
            )}
            <Dot />
            <span title="The feature cache: frames cut from the videos once, shared by every experiment on these clips">
              {cache === null ? (
                "cache: …"
              ) : cache.todo ? (
                <>
                  cache: <span className="mono text-warn">{formatBytes(cache.need_bytes)}</span> to write ({cacheText(cache)}),{" "}
                  <span className="mono">{formatBytes(cache.free_bytes)}</span> free
                </>
              ) : (
                <span>cache ready</span>
              )}
            </span>
          </>
        ) : experiment?.error ? (
          <span className="text-poor">{experiment.name} does not load</span>
        ) : null}
      </div>
      <div className="grid min-h-0 grid-cols-[208px_minmax(0,1fr)]">
        <aside className="chrome grid min-h-0 grid-rows-[28px_minmax(0,1fr)] border-r border-line bg-panel" data-tour="run-runs">
          <div className="flex items-center px-3 text-[11.5px] font-medium text-dim">Runs</div>
          <div className="min-h-0 overflow-y-auto">
            {runs.length ? (
              <RunList
                label="Runs"
                runs={runs}
                selected={run?.id ?? null}
                onSelect={(id) => useTrain.setState({ pinned: id })}
                name={(r) => shortLabel(r, experiment?.folds.length ?? 1)}
              />
            ) : (
              <p className="m-0 px-3 py-1 text-[11.5px] text-faint">Nothing run yet: a smoke test first</p>
            )}
          </div>
        </aside>
        <div className="grid min-h-0 grid-rows-[32px_minmax(0,1fr)_26px]">
          <div role="tablist" aria-label="Run views" data-tour="run-views" className="chrome flex items-end gap-1 border-b border-line px-3">
            {(["curves", "snippets"] as const).map((t) => (
              <button
                key={t}
                type="button"
                role="tab"
                aria-selected={tab === t}
                onClick={() => setTab(t)}
                className={cn(
                  "-mb-px border-b-2 px-2 pb-1.5 text-[12px]",
                  tab === t ? "border-accent text-text" : "border-transparent text-dim hover:text-text",
                )}
              >
                {t === "curves" ? "Curves" : "Snippets"}
                {t === "snippets" && snippets.length > 0 && <span className="mono ml-1 text-faint">{snippets.length}</span>}
              </button>
            ))}
            <span className="flex-1" />
            {run && <span className="mono truncate pb-1.5 text-[11.5px] text-dim">{run.label}</span>}
          </div>
          <div className="min-h-0 p-3">
            {tab === "curves" ? (
              run ? (
                <Curves rows={rows} planned={status?.planned ?? run.planned} className="h-full" />
              ) : (
                <div className="grid h-full place-items-center text-dim">The curves come with the first epoch</div>
              )
            ) : (
              <Snippets snippets={snippets} />
            )}
          </div>
          <div role="status" aria-label="Progress" className="chrome flex items-center gap-2 border-t border-line px-3 text-[11.5px] text-dim">
            <span className="min-w-0 truncate">{progressText(progress, status)}</span>
            {status?.status && <span className="ml-auto min-w-0 truncate text-faint">{status.status}</span>}
          </div>
        </div>
      </div>
    </section>
  );
}

function Dot() {
  return <span className="text-faint">·</span>;
}

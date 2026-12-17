// The Train path's Results step: the project's runs (real first, then smoke; and run
// folders opened from elsewhere, read only), each with its scores; for the chosen run
// its scores per test group and per clip (sortable), a clip's saved trace, the training
// curves; scoring again (its test groups or another list) as a job after asking; and
// "Use this network", which hands its best.pt to the Measure path. Scores only.
import { ChevronDown, FolderOpen } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { FileBrowser } from "@/components/FileBrowser";
import { asksFailed, startScoring } from "@/components/train/asks";
import { Curves } from "@/components/train/Curves";
import { Select } from "@/components/train/Field";
import { RunList, shortLabel } from "@/components/train/RunList";
import { ScoredTraceView } from "@/components/train/ScoredTraceView";
import { ScoreTable } from "@/components/train/ScoreTable";
import { UseNetwork } from "@/components/train/UseNetwork";
import { useRunFollow } from "@/components/train/useRunFollow";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { ApiError } from "@/lib/api";
import { getRun, getScores, runIdOf } from "@/lib/api/train";
import { formatValue } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import type { RunScores, RunSummary } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useApp } from "@/store";
import { loadTrain, patchRun, useTrain } from "@/stores/train";

/** The measures a run's line shows: correlation and inhale F1, as the scores name them. */
const BRIEF = ["correlation", "inhale_f1"];

/** "correlation 0.91 · inhale F1 0.88" from a scores summary. */
function briefScores(scores: RunScores): string {
  return scores.measures
    .filter((m) => BRIEF.includes(m.name))
    .map((m) => `${m.label} ${formatValue(scores.summary[m.name] ?? null)}`)
    .join(" · ");
}

/** A source's name in the picker: "its test groups", "list clips-2". */
const sourceLabel = (s: string) => (s === "test" ? "its test groups" : `list ${s}`);

export function Results() {
  const runs = useTrain((s) => s.runs);
  const extra = useTrain((s) => s.extra);
  const runId = useTrain((s) => s.runId);
  const lists = useApp((s) => s.project?.lists ?? []);
  const root = useApp((s) => s.project?.root ?? "");
  const all = useMemo(() => [...(runs ?? []), ...extra], [runs, extra]);
  const run = all.find((r) => r.id === runId) ?? all.find((r) => !r.smoke && r.scores.length) ?? all[0] ?? null;
  const [brief, setBrief] = useState<Record<string, string>>({});
  const [source, setSource] = useState<string | null>(null);
  const [scores, setScores] = useState<RunScores | null>(null);
  const [scoresFailed, setScoresFailed] = useState<string | null>(null);
  const [tab, setTab] = useState<"groups" | "clips" | "training">("groups");
  const [clip, setClip] = useState<string | null>(null);
  const [browse, setBrowse] = useState(false);
  const [busy, setBusy] = useState(false);
  const { rows } = useRunFollow(tab === "training" ? run : null);

  useEffect(() => {
    if (runs === null) void loadTrain();
  }, [runs]);

  // Each run's line: its test scores, read once.
  const scoredKey = all.map((r) => `${r.id}:${r.scores.includes("test")}`).join(",");
  useEffect(() => {
    let live = true;
    for (const r of all) {
      if (!r.scores.includes("test") || brief[r.id]) continue;
      void getScores(r.id, "test")
        .then((s) => live && setBrief((b) => ({ ...b, [r.id]: briefScores(s) })))
        .catch(() => undefined);
    }
    return () => {
      live = false;
    };
  }, [scoredKey]); // eslint-disable-line react-hooks/exhaustive-deps

  // The chosen run's scores: the source chosen, else its first.
  const sources = run?.scores ?? [];
  const shownSource = source && sources.includes(source) ? source : (sources[0] ?? null);
  useEffect(() => {
    setClip(null);
    if (!run || !shownSource) {
      setScores(null);
      return;
    }
    let live = true;
    setScoresFailed(null);
    getScores(run.id, shownSource)
      .then((s) => live && setScores(s))
      .catch((e) => live && (setScores(null), setScoresFailed(e instanceof ApiError ? e.detail : "Could not read the scores")));
    return () => {
      live = false;
    };
  }, [run?.id, shownSource, run?.modified]); // eslint-disable-line react-hooks/exhaustive-deps

  const choose = (id: string) => {
    useTrain.setState({ runId: id });
    setSource(null);
  };

  const score = async (list?: string) => {
    if (!run || busy) return;
    setBusy(true);
    try {
      const started = await startScoring(run.id, list ? { list } : {});
      if (!started) return;
      useApp.getState().showJob(started.job.id);
      const job = await runJob(started.job);
      const fresh = await getRun(run.id);
      patchRun(fresh);
      setBrief((b) => {
        const { [run.id]: _, ...rest } = b;
        return rest;
      });
      if (job.state === "done") setSource(list ?? "test");
    } catch (e) {
      useApp.getState().setNotice(asksFailed(e, "Could not score the run"));
    } finally {
      setBusy(false);
    }
  };

  const openFolder = async (path: string) => {
    try {
      const found = await getRun(runIdOf(path));
      const mine = all.find((r) => r.id === found.id);
      if (!mine) useTrain.setState((s) => ({ extra: [...s.extra, found] }));
      choose(found.id);
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError && e.status === 404 ? `No run in ${path}` : asksFailed(e, "Could not read the run"));
    }
  };

  if (runs !== null && !all.length)
    return (
      <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
        <Bar>
          <BarTitle>Results</BarTitle>
        </Bar>
        <div className="chrome grid place-items-center content-center gap-3 text-dim">
          No runs yet
          <Button onClick={() => useApp.getState().go("run")}>Train one</Button>
        </div>
      </section>
    );

  const ownRun = !!run && run.inside;
  const otherLists = lists.filter((l) => !l.error);
  // Runs by experiment (real ones, then its smoke tests), then those no experiment names
  // and those from elsewhere.
  const named = all.filter((r) => r.inside && r.experiment !== null);
  const groups: [string, RunSummary[], boolean][] = [
    ...[...new Set(named.map((r) => r.experiment!))].map(
      (e) => [e, [...named.filter((r) => r.experiment === e && !r.smoke), ...named.filter((r) => r.experiment === e && r.smoke)], true] as [string, RunSummary[], boolean],
    ),
    ["Other runs", all.filter((r) => r.inside && r.experiment === null), false],
    ["From elsewhere", all.filter((r) => !r.inside), false],
  ];

  return (
    <section className="grid h-full min-h-0 grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Results</BarTitle>
        {run && (
          <span className="mono min-w-0 truncate text-[11.5px] text-dim" title={run.path}>
            {run.label}
          </span>
        )}
        {run && !run.inside && <span className="text-[11.5px] whitespace-nowrap text-warn">read only</span>}
        <span className="flex-1" />
        <DropdownMenu modal={false}>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              data-tour="results-score"
              disabled={!ownRun || !run?.trained || busy}
              title={!ownRun ? "A run from elsewhere is read, never written to" : !run?.trained ? "No best.pt yet" : "Score best.pt again, or on another list"}
            >
              {busy ? "Scoring…" : "Score"} <ChevronDown size={13} />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-[240px]">
            <DropdownMenuItem disabled={run?.experiment === null} onSelect={() => void score()}>
              {run?.scores.includes("test") ? "Score its test groups again…" : "Score its test groups"}
            </DropdownMenuItem>
            {otherLists.length > 0 && <DropdownMenuSeparator />}
            {otherLists.map((l) => (
              <DropdownMenuItem key={l.name} onSelect={() => void score(l.name)}>
                <span className="min-w-0 truncate">
                  On <span className="mono">{l.name}</span>
                  {run?.scores.includes(l.name) ? " again…" : ""}
                </span>
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
        <UseNetwork checkpoint={run?.checkpoint ?? null} />
      </Bar>
      <div className="grid min-h-0 grid-cols-[236px_minmax(0,1fr)]">
        <aside className="chrome grid min-h-0 grid-rows-[28px_minmax(0,1fr)_auto] border-r border-line bg-panel" data-tour="results-runs">
          <div className="flex items-center px-3 text-[11.5px] font-medium text-dim">Runs</div>
          <div className="min-h-0 overflow-y-auto">
            {groups.map(([title, group, short]) =>
              group.length ? (
                <div key={title}>
                  <div className="mono truncate px-3 pt-1.5 pb-0.5 text-[11px] text-faint" title={title}>
                    {title}
                  </div>
                  <RunList
                    label={title}
                    runs={group}
                    selected={run?.id ?? null}
                    onSelect={choose}
                    name={short ? (r) => shortLabel(r, 2) : undefined}
                    detail={(r) => brief[r.id] ?? (r.scores.length ? r.scores.map(sourceLabel).join(", ") : r.status || "not started")}
                  />
                </div>
              ) : null,
            )}
          </div>
          <div className="border-t border-line p-2">
            <Button variant="ghost" className="w-full justify-start" onClick={() => setBrowse(true)} title="A run from elsewhere, read only">
              <FolderOpen size={14} /> Open a run folder…
            </Button>
          </div>
        </aside>
        <div className="grid min-h-0 grid-rows-[32px_minmax(0,1fr)]">
          <div className="chrome flex items-end gap-1 border-b border-line px-3">
            <div role="tablist" aria-label="Result views" data-tour="results-views" className="flex items-end gap-1">
              {(
                [
                  ["groups", "Test groups"],
                  ["clips", "Clips"],
                  ["training", "Training"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={tab === id}
                  onClick={() => setTab(id)}
                  className={cn(
                    "-mb-px border-b-2 px-2 pb-1.5 text-[12px]",
                    tab === id ? "border-accent text-text" : "border-transparent text-dim hover:text-text",
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
            <span className="flex-1" />
            {tab !== "training" && sources.length > 0 && (
              <div className="mb-1 flex items-center gap-1.5 text-[11.5px] text-dim">
                Scores on
                <div className="w-[170px]">
                  <Select
                    label="Scores on"
                    value={shownSource ?? ""}
                    onChange={setSource}
                    options={sources.map((s) => ({ value: s, label: sourceLabel(s) }))}
                  />
                </div>
              </div>
            )}
          </div>
          <div className="min-h-0 p-3">
            {!run ? null : tab === "training" ? (
              <Curves rows={rows} planned={run.planned} className="h-full" />
            ) : !shownSource ? (
              <div className="grid h-full place-items-center text-dim">
                {ownRun && run.trained ? "Not scored yet: Score its test groups" : run.trained ? "Not scored" : "No best.pt yet"}
              </div>
            ) : scoresFailed ? (
              <div className="grid h-full place-items-center text-poor">{scoresFailed}</div>
            ) : !scores ? (
              <div className="grid h-full place-items-center text-faint" aria-busy="true">
                …
              </div>
            ) : tab === "groups" ? (
              <div className="grid h-full min-h-0 grid-rows-[minmax(0,1fr)_auto] gap-2">
                <ScoreTable scores={scores} by="groups" />
                <Summary scores={scores} />
              </div>
            ) : (
              <div className="grid h-full min-h-0 grid-rows-[minmax(0,1fr)_minmax(0,1.1fr)] gap-2">
                <ScoreTable scores={scores} by="clips" selected={clip} onSelect={setClip} />
                <ScoredTraceView runId={run.id} clip={clip} />
              </div>
            )}
          </div>
        </div>
      </div>
      <FileBrowser
        open={browse}
        onOpenChange={setBrowse}
        mode="folder"
        title="Open a run folder (read only)"
        start={root ? `${root}/runs` : undefined}
        onChoose={(path) => void openFolder(path)}
      />
    </section>
  );
}

/** The scores over every clip, and the head threshold they were scored at. */
function Summary({ scores }: { scores: RunScores }) {
  return (
    <div aria-label="Over every clip" className="flex flex-wrap items-baseline gap-x-4 gap-y-1 px-1 text-[11.5px] text-dim">
      <span className="text-faint">all clips</span>
      {scores.measures.map((m) => (
        <span key={m.name}>
          {m.label} <span className="mono text-text">{formatValue(scores.summary[m.name] ?? null)}</span>
        </span>
      ))}
      {scores.head_threshold !== null && (
        <span className="text-faint">
          head threshold <span className="mono">{formatValue(scores.head_threshold)}</span>
        </span>
      )}
    </div>
  );
}

import { ChevronDown, ChevronRight } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { FolderView, MAX_ROWS } from "@/components/FileBrowser";
import { Name } from "@/components/Name";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api";
import { createList, type NewList as NewListBody } from "@/lib/api/lists";
import { distinctKeep, formatCount } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import { baseName } from "@/lib/paths";
import { refreshProject } from "@/lib/project";
import { DEFAULT_GLOB, rateOk } from "@/lib/usePreview";
import { cn } from "@/lib/utils";
import { useApp } from "@/store";
import { endNewList, setListName } from "@/stores/lists";
import { DERIVE_DEFAULTS, isListName, listNameFor, sizeText } from "./naming";
import { SensorMark } from "./SensorMark";
import { namingBody, useTrainPreview } from "./useTrainPreview";

const FOLDER_KEY = "zephyr.train-videos:";
const LISTED = ["dir", "video"] as const;

function stored(key: string): string | undefined {
  try {
    return localStorage.getItem(key) ?? undefined;
  } catch {
    return undefined;
  }
}

/**
 * A new clip list from a folder of videos (`clips scan` without a network): the folder,
 * its Files pattern, the frame, a name, and (on demand) how the files are named. Each
 * video's session and breathing file are shown before the list is made.
 */
export function NewList({ canCancel }: { canCancel: boolean }) {
  const project = useApp((s) => s.project);
  const root = project?.root ?? "";
  const taken = project?.lists.map((l) => l.name) ?? [];
  const [start] = useState(() => stored(FOLDER_KEY + root));
  const p = useTrainPreview();
  const [name, setName] = useState("");
  const [named, setNamed] = useState(false);
  const [divisor, setDivisor] = useState(1);
  const [fps, setFps] = useState("");
  const [others, setOthers] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  // The name follows the folder until the user types one.
  useEffect(() => {
    if (!named && p.folder) setName(listNameFor(baseName(p.folder), taken));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.folder, named]);
  useEffect(() => setProblem(null), [p.folder, p.pattern, p.naming]);
  const videos = p.preview?.videos ?? null;
  const n = videos?.length ?? 0;
  const unmatched = videos?.filter((v) => v.group === null).length ?? 0;
  // A name the pattern misses has no timestamps or sensor file to look for: it is
  // counted as not matching only, so no frame rate is asked for because of it.
  const matched = n - unmatched;
  const lacking = videos?.filter((v) => v.group !== null && !v.has_timestamps).length ?? 0;
  const unsensed = videos?.filter((v) => v.group !== null && !v.has_sensor).length ?? 0;
  useEffect(() => {
    if (p.badNaming || unmatched > 0) setOthers(true);
  }, [p.badNaming, unmatched]);

  const keep = useMemo(() => distinctKeep((videos ?? []).slice(0, MAX_ROWS).map((v) => v.name)), [videos]);
  const frames = p.preview?.frames ?? [];
  const size = frames.find((f) => f.divisor === divisor)?.size ?? null;
  const nameTaken = taken.includes(name);
  const why = p.pending
    ? "Reading the folder"
    : !n
      ? "Choose a folder with videos"
      : unmatched
        ? "Some names do not match the pattern: see Other file names"
        : unsensed
          ? "Every video needs its sensor file: narrow Files to those with one, then Add videos for the others"
          : lacking && !rateOk(fps)
          ? "Give the frames per second"
          : !isListName(name)
            ? "Name: letters, digits, . _ - (starting and ending with a letter or digit)"
            : nameTaken
              ? "A list of this name exists"
              : null;

  const make = async () => {
    if (why || !p.folder || !project) return;
    const body: NewListBody = {
      name,
      folder: p.folder,
      ...(p.pattern !== DEFAULT_GLOB ? { glob: p.pattern } : {}),
      ...namingBody(p.naming),
      ...(divisor !== 1 ? { divisor } : {}),
      ...(lacking ? { frame_rate: Number(fps) } : {}),
    };
    try {
      localStorage.setItem(FOLDER_KEY + root, p.folder);
    } catch {
      // The folder view then starts at home next time.
    }
    setBusy(true);
    setProblem(null);
    useApp.getState().setNotice(null);
    try {
      const started = await createList(body);
      const job = await runJob(started.job);
      if (job.state !== "done") return; // the status bar and the log say why
      await refreshProject();
      setListName(name);
      endNewList();
      useApp.getState().go("train-snout");
    } catch (e) {
      if (!alive.current) return;
      if (e instanceof ApiError && e.reason === "list_exists") setProblem(`${name}.toml exists: choose another name`);
      else {
        if (e instanceof ApiError && e.reason === "bad_naming") setOthers(true);
        setProblem(e instanceof ApiError ? e.detail : "Could not make the list");
      }
    } finally {
      if (alive.current) setBusy(false);
    }
  };

  const label = "w-fit text-dim";
  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>New clip list</BarTitle>
        <span className="flex-1" />
        {canCancel && !busy && (
          <Button variant="ghost" onClick={endNewList} title="Back to the open list">
            Cancel
          </Button>
        )}
        <Tooltip content={busy ? null : why} side="bottom">
          <span tabIndex={why && !busy ? 0 : undefined} data-tour="train-new-make">
            <Button variant="primary" disabled={!!why || busy} onClick={() => void make()}>
              {busy ? "Reading videos…" : "Make the list"}
            </Button>
          </span>
        </Tooltip>
      </Bar>
      <div className="grid min-h-0 grid-cols-[minmax(0,1fr)_300px] gap-3 p-3">
        <FolderView mode="folder" kinds={LISTED} start={start} onFolder={p.showFolder} autoFocus tour="train-new-folder" />
        <aside aria-label="Found" data-tour="train-new-found" className="chrome flex min-h-0 flex-col gap-2.5 overflow-hidden rounded-md border border-line bg-panel p-3">
          <div className="grid gap-0.5">
            {p.error ? (
              <span className="text-poor">{p.error}</span>
            ) : videos === null ? (
              <span className="text-faint">…</span>
            ) : n === 0 ? (
              <span className="text-[15px] text-dim">{p.pattern === DEFAULT_GLOB ? "No videos here" : "No videos match"}</span>
            ) : (
              <span className="text-[20px] leading-tight font-semibold">
                <span className="mono">{formatCount(n)}</span> {n === 1 ? "video" : "videos"}
                <span className="ml-1.5 text-[12.5px] font-normal text-dim">
                  in <span className="mono">{formatCount(p.preview!.groups)}</span> {p.preview!.groups === 1 ? "session" : "sessions"}
                </span>
              </span>
            )}
            {unmatched > 0 && (
              <span className="text-poor">
                <span className="mono">{unmatched}</span> {unmatched === 1 ? "name does" : "names do"} not match the pattern
              </span>
            )}
            {matched > 0 && (
              <span className={cn("flex items-center gap-1.5", unsensed ? "text-poor" : "text-dim")}>
                <SensorMark sensor={unsensed < matched} />
                {unsensed === 0 ? (
                  "every video has a sensor file"
                ) : (
                  <span>
                    <span className="mono">{unsensed}</span> without a sensor file
                  </span>
                )}
              </span>
            )}
            {lacking > 0 && (
              <Tooltip content="Their frame times are unknown: give the rate they were recorded at" side="left">
                <span className="w-fit text-warn">
                  <span className="mono">{lacking}</span> without a timestamps file
                </span>
              </Tooltip>
            )}
          </div>

          <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)] gap-2">
            <label className="grid gap-1">
              <span className={label}>Name</span>
              <Input
                className="mono"
                aria-label="List name"
                spellCheck={false}
                value={name}
                aria-invalid={!!name && (!isListName(name) || nameTaken)}
                onChange={(e) => {
                  setNamed(true);
                  setName(e.target.value);
                }}
              />
            </label>
            <label className="grid gap-1">
              <Tooltip content="Which files of the folder are videos: * matches anything" side="left">
                <span className={label}>Files</span>
              </Tooltip>
              <Input
                className="mono"
                aria-label="Files"
                spellCheck={false}
                value={p.glob}
                placeholder={DEFAULT_GLOB}
                onChange={(e) => p.setGlob(e.target.value)}
              />
            </label>
          </div>

          <div className="grid gap-1" data-tour="train-new-frame">
            <Tooltip
              content="The size every frame is shrunk to before the crop; Snout can change it later"
              side="left"
            >
              <span className={cn(label, "flex gap-2")}>
                Frame
                {size && <span className="mono text-text">{sizeText(size)}</span>}
              </span>
            </Tooltip>
            <div role="radiogroup" aria-label="Frame" className="grid grid-cols-4 gap-1">
              {(frames.length ? frames : [1, 2, 3, 4].map((d) => ({ label: d === 1 ? "native" : `1/${d}`, divisor: d, size: null }))).map((f) => (
                <Button
                  key={f.divisor}
                  size="sm"
                  role="radio"
                  aria-checked={divisor === f.divisor}
                  aria-pressed={divisor === f.divisor}
                  title={f.size ? sizeText(f.size) : undefined}
                  onClick={() => setDivisor(f.divisor)}
                >
                  {f.label}
                </Button>
              ))}
            </div>
          </div>

          {lacking > 0 && (
            <label className="grid gap-1">
              <span className={label}>Frames per second</span>
              <Input
                className="mono w-[110px]"
                inputMode="decimal"
                required
                aria-required
                aria-invalid={fps.trim() !== "" && !rateOk(fps)}
                value={fps}
                placeholder="e.g. 60"
                onChange={(e) => setFps(e.target.value)}
              />
            </label>
          )}

          <div className="grid gap-1.5">
            <button
              type="button"
              aria-expanded={others}
              onClick={() => setOthers((o) => !o)}
              className="flex w-fit cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-dim hover:text-text"
            >
              {others ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              Other file names
            </button>
            {others && (
              <div className="grid gap-1.5">
                {(
                  [
                    ["pattern", "Name pattern", "A regex on each video's name; (?P<group>…) is its session"],
                    ["timestamps", "Timestamps", "Each video's timestamps file beside it: {stem} and the pattern's groups"],
                    ["thermistor", "Breathing file", "Each video's breathing sensor file beside it: {stem} and the pattern's groups"],
                  ] as const
                ).map(([key, text, tip]) => (
                  <label key={key} className="grid grid-cols-[86px_minmax(0,1fr)] items-center gap-2">
                    <Tooltip content={tip} side="left">
                      <span className="w-fit text-[11.5px] text-dim">{text}</span>
                    </Tooltip>
                    <Input
                      className="mono h-[24px] text-[11.5px]"
                      aria-label={text}
                      spellCheck={false}
                      value={p.naming[key]}
                      placeholder={DERIVE_DEFAULTS[key]}
                      onChange={(e) => p.setNaming({ ...p.naming, [key]: e.target.value })}
                    />
                  </label>
                ))}
              </div>
            )}
          </div>

          {problem && <span className="text-poor">{problem}</span>}

          {n > 0 && (
            <ul aria-label="Videos" className="m-0 min-h-0 flex-1 list-none overflow-y-auto border-t border-line p-0 pt-1.5">
              {videos!.slice(0, MAX_ROWS).map((v) => (
                <li key={v.path} className="flex h-[22px] items-center gap-2 text-dim" title={v.path}>
                  <SensorMark sensor={v.has_sensor} />
                  <Name text={v.name} keep={keep} className="flex-1" />
                  {v.group === null ? (
                    <span className="flex-none text-[11.5px] text-poor">no match</span>
                  ) : (
                    <span className="mono max-w-[38%] flex-none truncate text-[11.5px] text-faint" title={`Session ${v.group}`}>
                      {v.group}
                    </span>
                  )}
                  {v.group !== null && !v.has_timestamps && (
                    <i className="inline-block h-[6px] w-[6px] flex-none rounded-full bg-warn" title="No timestamps file" />
                  )}
                </li>
              ))}
              {n > MAX_ROWS && (
                <li className="flex h-[22px] items-center text-faint">
                  and <span className="mono mx-1">{formatCount(n - MAX_ROWS)}</span> more
                </li>
              )}
            </ul>
          )}
        </aside>
      </div>
    </section>
  );
}

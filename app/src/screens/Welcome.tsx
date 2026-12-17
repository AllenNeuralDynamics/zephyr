import { createContext, useContext, useEffect, useRef, useState } from "react";
import { openProjectFolder } from "@/lib/project";
import { enterTrain } from "@/lib/trainNav";
import type { Recent } from "@/lib/types";
import { isTyping } from "@/lib/utils";
import { parentFolder, relativeDay } from "@/lib/when";
import { currentSet, resumeStep, useApp } from "@/store";

/** Recent projects listed under "Resume a project". */
const RECENT_SHOWN = 5;

const ENTRY = "[data-entry]";

/** Below this canvas height (a short window with the log open) entries drop their second line. */
const COMPACT_BELOW = 480;
const Compact = createContext(false);

function Icon({ d, stroke = "var(--accent)" }: { d: string; stroke?: string }) {
  return (
    <svg width="26" height="20" viewBox="0 0 26 20" aria-hidden="true" className="flex-none">
      <path d={d} fill="none" stroke={stroke} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

const choice =
  "flex w-full items-center gap-3 rounded-lg border border-line bg-panel px-3.5 text-left text-[13.5px] text-text";

function Choice({
  icon,
  title,
  sub,
  onClick,
  disabled,
  tour,
}: {
  icon: React.ReactNode;
  title: string;
  sub: string;
  onClick?: () => void;
  disabled?: boolean;
  /** Its guided-tour anchor (`data-tour`). */
  tour?: string;
}) {
  const compact = useContext(Compact);
  return (
    <button
      type="button"
      data-entry={disabled ? undefined : ""}
      data-tour={tour}
      onClick={onClick}
      disabled={disabled}
      className={`${choice} ${compact ? "py-2" : "py-3"} enabled:hover:border-accent disabled:opacity-55`}
    >
      {icon}
      <span>
        {title}
        {!compact && <span className="block text-[12px] text-dim">{sub}</span>}
      </span>
    </button>
  );
}

function RecentRow({ recent }: { recent: Recent }) {
  const when = relativeDay(recent.opened);
  return (
    <button
      type="button"
      data-entry=""
      title={recent.path}
      onClick={() => void openProjectFolder(recent.path)}
      className="flex w-full items-baseline gap-2.5 border-0 border-t border-solid border-line bg-transparent py-1.5 pr-3.5 pl-[52px] text-left hover:bg-raise focus-visible:outline-offset-[-2px]"
    >
      <b className="font-semibold">{recent.name}</b>
      <span className="min-w-0 flex-1 truncate text-[11.5px] text-dim">{parentFolder(recent.path)}</span>
      {when && <span className="flex-none text-[11.5px] text-faint">{when}</span>}
    </button>
  );
}

type WelcomeProps = {
  /** Open the folder browser to choose or create a project folder; "train": then enter the Train path. */
  onChooseProject: (intent?: "measure" | "train") => void;
  /** Open the folder browser for a new inference project (then its network, then videos). */
  onNewProject?: () => void;
};

/**
 * "I want to…": measure, train, resume one of the recent projects, or open a
 * project folder. Up and Down move through every entry, Enter takes it.
 */
export function Welcome({ onChooseProject, onNewProject }: WelcomeProps) {
  const session = useApp((s) => s.session);
  const project = useApp((s) => s.project);
  const go = useApp((s) => s.go);
  const list = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLElement>(null);
  const [compact, setCompact] = useState(false);
  const recent = (session?.recent ?? []).slice(0, RECENT_SHOWN);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e) || !list.current) return;
      const entries = [...list.current.querySelectorAll<HTMLElement>(ENTRY)];
      if (!entries.length) return;
      const at = entries.indexOf(document.activeElement as HTMLElement);
      const down = e.key === "ArrowDown";
      const next =
        at < 0 ? (down ? 0 : entries.length - 1) : Math.min(entries.length - 1, Math.max(0, at + (down ? 1 : -1)));
      e.preventDefault();
      entries[next]!.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const measure = () => setCompact(el.clientHeight > 0 && el.clientHeight < COMPACT_BELOW);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return (
    <Compact.Provider value={compact}>
      <section
        ref={canvas}
        className="chrome grid h-full place-items-center overflow-y-auto"
        style={{ background: "radial-gradient(ellipse at 50% 40%, #16191D 0, var(--bg) 70%)" }}
      >
        <div ref={list} className="grid w-[min(400px,92%)] gap-2">
          <h1 className={compact ? "m-0 text-[18px] font-semibold" : "m-0 mb-2 text-[22px] font-semibold"}>
            I want to…
          </h1>
          <Choice
            icon={<Icon d="M1 10c3 0 3-8 6-8s3 16 6 16 3-12 6-12 3 4 6 4" />}
            tour="start-measure"
            title="Measure breathing in my videos"
            sub="Uses a network you already have"
            onClick={() => (project ? go(resumeStep(currentSet(useApp.getState()))) : onChooseProject())}
          />
          {onNewProject && (
            <Choice
              icon={<Icon d="M3 6h7l2 2h11v9H3zM13 10v5M10.5 12.5h5" stroke="var(--dim)" />}
              tour="start-new"
              title="New inference project…"
              sub="A folder, a network, then the videos"
              onClick={onNewProject}
            />
          )}
          <Choice
            icon={<Icon d="M2 17 9 10l5 4 10-11" stroke="var(--dim)" />}
            tour="start-train"
            title="Train a network on my setup"
            sub="Needs recordings with a breathing sensor"
            onClick={() => (project ? enterTrain() : onChooseProject("train"))}
          />
          {recent.length > 0 && (
            <div
              role="group"
              aria-label="Resume a project"
              data-tour="start-recent"
              className="overflow-hidden rounded-lg border border-line bg-panel"
            >
              <div className={`flex items-center gap-3 px-3.5 text-[13.5px] ${compact ? "py-2" : "py-3"}`}>
                <Icon d="M13 4a6.5 6.5 0 1 1-6.2 4.5M6 3v6h6" stroke="var(--dim)" />
                Resume a project
              </div>
              {recent.map((r) => (
                <RecentRow key={r.path} recent={r} />
              ))}
            </div>
          )}
          <Choice
            icon={<Icon d="M3 6h7l2 2h11v9H3z" stroke="var(--dim)" />}
            tour="start-open"
            title="Open a project…"
            sub="Choose its folder"
            onClick={() => onChooseProject()}
          />
        </div>
      </section>
    </Compact.Provider>
  );
}

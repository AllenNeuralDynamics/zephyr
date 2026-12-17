import { X } from "lucide-react";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import { addSetClip, errorText, setRecording } from "@/lib/api";
import { addListClip, getGroups, listRecording } from "@/lib/api/lists";
import type { Job } from "@/lib/types";
import { rateOk } from "@/lib/usePreview";
import { cn } from "@/lib/utils";
import { ACCEPT_TABLE, ACCEPT_VIDEO, type Accept, FileBrowser } from "./FileBrowser";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "./ui/dialog";
import { Input } from "./ui/input";
import { WhyDisabled } from "./ui/tooltip";

/** Where the recording goes: a Train list (session and sensor asked) or a Measure set (neither). */
export type AddDataTarget = { kind: "list"; name: string } | { kind: "set"; name: string };

type AddDataProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  target: AddDataTarget;
  /** Where the video browser starts. */
  start?: string;
  /** The server started reading the added video's frame; the folder it came from. */
  onStarted: (job: Job, folder: string) => void;
};

const folderOf = (path: string) => path.slice(0, path.lastIndexOf("/")) || undefined;
const nameOf = (path: string) => path.slice(path.lastIndexOf("/") + 1);
const stemOf = (path: string) => nameOf(path).replace(/\.[^.]+$/, "");
/** A stated rate as the field shows it: 60000/1001 is "59.94". */
export const rateText = (rate: number) => String(Math.round(rate * 1000) / 1000);

/**
 * Add data: one recording by picking its files, for a recording no name pattern fits
 * (a folder that follows one naming is added with Add videos). The video, on a Train
 * list its session (default: the video's stem, so each recording is its own) and its
 * sensor file, and its timing: a timestamps file or a frame rate. A rate the video's
 * metadata states prefills the field, marked so: nothing uses it until Add. Its
 * timestamps and sensor files, when the server finds them next to it by the naming,
 * fill their fields (marked "found next to the video"), never one the user filled.
 */
export function AddDataDialog({ open, onOpenChange, target, start, onStarted }: AddDataProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="w-[min(600px,calc(100%-32px))]" data-testid="add-data">
        {open && <Body target={target} start={start} onCancel={() => onOpenChange(false)} onStarted={onStarted} />}
      </DialogContent>
    </Dialog>
  );
}

type Browse = null | "video" | "sensor" | "timestamps";

function Body({ target, start, onCancel, onStarted }: { target: AddDataTarget; start?: string; onCancel: () => void; onStarted: AddDataProps["onStarted"] }) {
  const train = target.kind === "list";
  const [video, setVideo] = useState<string | null>(null);
  const [session, setSession] = useState("");
  const [sessionEdited, setSessionEdited] = useState(false);
  const [sessions, setSessions] = useState<string[]>([]);
  const [sensor, setSensor] = useState<string | null>(null);
  const [timing, setTiming] = useState<"timestamps" | "rate">("timestamps");
  const [timestamps, setTimestamps] = useState<string | null>(null);
  // Which file fields were filled from the video's folder (marked), and which by hand
  // (a later video never replaces those).
  const [found, setFound] = useState({ timestamps: false, sensor: false });
  const [byHand, setByHand] = useState({ timestamps: false, sensor: false });
  const picked = useRef(0);
  const [fps, setFps] = useState("");
  const [stated, setStated] = useState<number | null>(null);
  const [browse, setBrowse] = useState<Browse>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const listId = useId();

  useEffect(() => {
    if (target.kind !== "list") return;
    let live = true;
    getGroups(target.name)
      .then((g) => live && setSessions(g.groups.map((x) => x.name)))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [target.kind, target.name]);

  const pickVideo = (path: string) => {
    setVideo(path);
    setProblem(null);
    if (!sessionEdited) setSession(stemOf(path));
    setStated(null);
    // Files found for an earlier video were not the user's: they go with it.
    if (!byHand.timestamps && found.timestamps) setTimestamps(null);
    if (!byHand.sensor && found.sensor) setSensor(null);
    setFound({ timestamps: false, sensor: false });
    const ask = ++picked.current;
    (target.kind === "list" ? listRecording(target.name, path) : setRecording(target.name, path))
      .then((r) => {
        if (ask !== picked.current) return; // another video was picked since
        setStated(r.frame_rate);
        // Prefilled only: the user sees it marked and checks it before pressing Add.
        setFps(r.frame_rate === null ? "" : rateText(r.frame_rate));
        const stamps = !byHand.timestamps && r.timestamps !== null;
        const sensed = train && !byHand.sensor && r.thermistor !== null;
        if (stamps) {
          setTimestamps(r.timestamps);
          setTiming("timestamps");
        }
        if (sensed) setSensor(r.thermistor);
        setFound({ timestamps: stamps, sensor: sensed });
      })
      .catch(() => {
        if (ask === picked.current) setFps("");
      });
  };
  const chooseSensor = (path: string | null) => {
    setSensor(path);
    setByHand((h) => ({ ...h, sensor: true }));
    setFound((f) => ({ ...f, sensor: false }));
  };

  const fromFile = stated !== null && fps === rateText(stated);
  const why = !video
    ? "Choose the video"
    : timing === "timestamps" && !timestamps
      ? "Choose its timestamps file, or give its frame rate"
      : timing === "rate" && !rateOk(fps)
        ? "Give the frames per second"
        : null;

  const add = async () => {
    if (why || !video) return;
    setBusy(true);
    setProblem(null);
    const timed = timing === "timestamps" ? { timestamps: timestamps! } : { frame_rate: Number(fps) };
    try {
      const started =
        target.kind === "list"
          ? await addListClip(target.name, {
              video,
              ...timed,
              ...(session.trim() ? { group: session.trim() } : {}),
              ...(sensor ? { thermistor: sensor } : {}),
            })
          : await addSetClip(target.name, { video, ...timed });
      onStarted(started.job, folderOf(video) ?? "");
    } catch (e) {
      setProblem(errorText(e, "Could not add the recording"));
      setBusy(false);
    }
  };

  const near = video ? folderOf(video) : start;
  const browser: Record<Exclude<Browse, null>, { title: string; what: string; accept: Accept; start?: string; choose: (p: string) => void }> = {
    video: { title: "Choose the video", what: "a video file", accept: ACCEPT_VIDEO, start: video ? folderOf(video) : start, choose: pickVideo },
    sensor: { title: "Choose its sensor file (.parquet or .csv)", what: "a sensor file", accept: ACCEPT_TABLE, start: sensor ? folderOf(sensor) : near, choose: chooseSensor },
    timestamps: {
      title: "Choose its timestamps file (.parquet or .csv)",
      what: "a timestamps file",
      accept: ACCEPT_TABLE,
      start: timestamps ? folderOf(timestamps) : near,
      choose: (p) => {
        setTimestamps(p);
        setTiming("timestamps");
        setByHand((h) => ({ ...h, timestamps: true }));
        setFound((f) => ({ ...f, timestamps: false }));
      },
    },
  };
  const shown = browse ? browser[browse] : null;

  return (
    <>
      <DialogTitle>Add data to {target.name}</DialogTitle>
      <DialogDescription className="text-dim">One recording, by its files: for a name no pattern fits.</DialogDescription>
      <div className="grid grid-cols-[96px_minmax(0,1fr)] items-start gap-x-3 gap-y-3.5 py-1">
        <Label>Video</Label>
        <PathRow path={video} empty="No video chosen" label="Video" onBrowse={() => setBrowse("video")} />

        {train && (
          <>
            <Label htmlFor={`${listId}-session`}>Session</Label>
            <div className="grid gap-1">
              <Input
                id={`${listId}-session`}
                aria-label="Session"
                className="mono"
                list={`${listId}-sessions`}
                spellCheck={false}
                value={session}
                placeholder="the video's name"
                onChange={(e) => {
                  setSession(e.target.value);
                  setSessionEdited(true);
                }}
              />
              <datalist id={`${listId}-sessions`}>
                {sessions.map((s) => (
                  <option key={s} value={s} />
                ))}
              </datalist>
              <span className="text-[11.5px] text-faint">
                {session.trim() && sessions.includes(session.trim())
                  ? "With that session's recordings: they are split together"
                  : "Its own session; give an existing one to keep recordings together"}
              </span>
            </div>

            <Label>Sensor file</Label>
            <div className="grid gap-1">
              <PathRow
                path={sensor}
                empty="None"
                label="Sensor file"
                onBrowse={() => setBrowse("sensor")}
                onClear={sensor ? () => chooseSensor(null) : undefined}
              />
              <span className="text-[11.5px] text-faint">
                {found.sensor && (
                  <>
                    <Found />
                    {" · "}
                  </>
                )}
                {sensor ? "Columns Time and Signal" : "Optional: without one, the recording has no breathing to learn from"}
              </span>
            </div>
          </>
        )}

        <Label>Timing</Label>
        <div role="radiogroup" aria-label="Timing" className="grid gap-2">
          <label className="flex min-w-0 items-center gap-2">
            <input
              type="radio"
              name={`${listId}-timing`}
              className="accent-[var(--color-accent)]"
              aria-label="Timestamps file"
              checked={timing === "timestamps"}
              onChange={() => setTiming("timestamps")}
            />
            <span className="w-[112px] flex-none">Timestamps file</span>
            <PathRow path={timestamps} empty="None" label="Timestamps file" onBrowse={() => setBrowse("timestamps")} />
          </label>
          {found.timestamps && (
            <span className="-mt-1 pl-[140px] text-[11.5px]">
              <Found />
            </span>
          )}
          <div className="grid gap-1">
            <label className="flex items-center gap-2">
              <input
                type="radio"
                name={`${listId}-timing`}
                className="accent-[var(--color-accent)]"
                aria-label="Frame rate"
                checked={timing === "rate"}
                onChange={() => setTiming("rate")}
              />
              <span className="w-[112px] flex-none">Frame rate</span>
              <Input
                aria-label="Frames per second"
                className="mono w-[96px]"
                inputMode="decimal"
                value={fps}
                placeholder="e.g. 60"
                aria-invalid={timing === "rate" && fps.trim() !== "" && !rateOk(fps)}
                onFocus={() => setTiming("rate")}
                onChange={(e) => {
                  setFps(e.target.value);
                  setTiming("rate");
                }}
              />
              <span className="text-dim">Hz</span>
            </label>
            {fromFile && (
              <span className="pl-[140px] text-[11.5px] text-warn" role="note">
                from the file: <span className="mono">{rateText(stated!)}</span> fps — check it
              </span>
            )}
          </div>
        </div>
      </div>
      <DialogFooter>
        {problem && (
          <span className="mr-auto min-w-0 truncate text-poor" title={problem}>
            {problem}
          </span>
        )}
        <Button variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <WhyDisabled why={busy ? null : why} side="top">
          <Button variant="primary" disabled={!!why || busy} onClick={() => void add()}>
            {busy ? "Adding…" : "Add"}
          </Button>
        </WhyDisabled>
      </DialogFooter>
      {shown && (
        <FileBrowser
          open
          onOpenChange={(o) => !o && setBrowse(null)}
          mode="file"
          title={shown.title}
          what={shown.what}
          actionLabel="Choose"
          accept={shown.accept}
          start={shown.start}
          onChoose={shown.choose}
        />
      )}
    </>
  );
}

/** The mark on a file field the server filled from the video's folder. */
function Found() {
  return (
    <span className="text-accent" role="note">
      found next to the video
    </span>
  );
}

function Label({ children, htmlFor }: { children: ReactNode; htmlFor?: string }) {
  return (
    <label htmlFor={htmlFor} className="pt-1.5 text-dim">
      {children}
    </label>
  );
}

/** A chosen file (its name, the full path on hover) with Browse, and a clear button when given. */
function PathRow({ path, empty, label, onBrowse, onClear }: { path: string | null; empty: string; label: string; onBrowse: () => void; onClear?: () => void }) {
  return (
    <span className="flex min-w-0 flex-1 items-center gap-2">
      <span
        className={cn("mono h-7 min-w-0 flex-1 truncate rounded-md border border-line bg-bg px-2 py-1 text-[12px]", path ? "text-text" : "text-faint")}
        title={path ?? undefined}
        aria-label={`${label} chosen`}
      >
        {path ? nameOf(path) : empty}
      </span>
      {onClear && (
        <Button size="icon" variant="ghost" className="h-6 w-6 flex-none" aria-label={`No ${label.toLowerCase()}`} title="None" onClick={onClear}>
          <X size={13} />
        </Button>
      )}
      <Button size="sm" className="flex-none" aria-label={`Browse for the ${label.toLowerCase()}`} onClick={onBrowse}>
        Browse…
      </Button>
    </span>
  );
}

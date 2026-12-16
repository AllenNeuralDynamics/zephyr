import { useEffect, useState } from "react";
import { CheckpointPicker } from "@/components/CheckpointPicker";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { ApiError, copySet, planCopy } from "@/lib/api";
import { formatCount } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import { startNewSet } from "@/lib/measureNav";
import { closeNetworkDialog, copyName, setNameProblem, useNetworkDialog } from "@/lib/network";
import { checkpointLabel } from "@/lib/paths";
import { refreshProject } from "@/lib/project";
import type { CopyPlan } from "@/lib/types";
import { CHECKPOINT_KEY, store } from "@/screens/Videos";
import { currentSet, useApp } from "@/store";

/** The shell's network dialogs: Change network…, and a new project's network. */
export function NetworkDialogs() {
  const open = useNetworkDialog((s) => s.open);
  return (
    <>
      <Dialog open={open === "change"} onOpenChange={(o) => !o && closeNetworkDialog()}>
        {open === "change" && <ChangeNetwork />}
      </Dialog>
      <Dialog open={open === "new-project"} onOpenChange={(o) => !o && closeNetworkDialog()}>
        {open === "new-project" && <NewProjectNetwork />}
      </Dialog>
    </>
  );
}

const size = ([w, h]: readonly [number, number]) => `${w}×${h}`;

/** What the copy keeps, in one line. */
export function carryText(plan: CopyPlan): string {
  if (plan.carry) return `The ${formatCount(plan.placed)} ${plan.placed === 1 ? "crop comes" : "crops come"} along: the frame and the crop are the same size.`;
  if (plan.placed === 0) return "No crop is placed yet: you place them on the Snout step.";
  return `No crop comes along: ${plan.why}. You place them again on the Snout step.`;
}

/**
 * Change network…: a new set of the same videos for another checkpoint. The set open
 * now is only read: its crops, predictions and quality reports stay as they are.
 */
function ChangeNetwork() {
  const project = useApp((s) => s.project);
  const set = useApp(currentSet);
  const [checkpoint, setCheckpoint] = useState<string | null>(() => useNetworkDialog.getState().checkpoint ?? null);
  const [plan, setPlan] = useState<CopyPlan | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [taken, setTaken] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const names = project?.sets.map((s) => s.name) ?? [];

  useEffect(() => {
    if (!set || !checkpoint) return;
    let live = true;
    setPlan(null);
    setFailed(null);
    planCopy(set.name, checkpoint)
      .then((p) => {
        if (!live) return;
        setPlan(p);
        const now = useApp.getState().project;
        const label = now?.checkpoints.find((c) => c.path === checkpoint)?.label;
        setName(copyName(set.name, checkpoint, now?.sets.map((s) => s.name) ?? [], label));
      })
      .catch((e) => live && setFailed(e instanceof ApiError ? e.detail : "Could not read the network"));
    return () => {
      live = false;
    };
  }, [set?.name, checkpoint]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!set || !project) return null;
  const problem = taken === name ? "A set of this name exists" : name ? setNameProblem(name, names) : null;

  const make = async () => {
    if (!checkpoint || !plan || problem || !name || busy) return;
    setBusy(true);
    try {
      const made = await copySet(set.name, { name, checkpoint });
      if (made.job) {
        const job = await runJob(made.job);
        if (job.state !== "done") return;
      }
      await refreshProject();
      const app = useApp.getState();
      app.setSetName(made.name);
      closeNetworkDialog();
      app.go("snout");
      app.setNotice(
        made.carried
          ? `Made ${made.name} for ${checkpointLabel(checkpoint)}: its crops came along; nothing is predicted yet`
          : `Made ${made.name} for ${checkpointLabel(checkpoint)}: place its crops`,
      );
    } catch (e) {
      if (e instanceof ApiError && e.reason === "set_exists") setTaken(name);
      else setFailed(e instanceof ApiError ? e.detail : "Could not make the set");
    } finally {
      setBusy(false);
    }
  };

  return (
    <DialogContent className="w-[min(440px,calc(100%-32px))]">
      <DialogTitle>Change network</DialogTitle>
      <DialogDescription>
        Makes a new set of the same videos for another network. <b className="font-medium text-text">{set.name}</b>, its
        crops and predictions stay as they are.
      </DialogDescription>
      <label className="grid gap-1">
        <span className="text-dim">Network</span>
        <CheckpointPicker
          checkpoints={project.checkpoints.filter((c) => c.path !== set.checkpoint)}
          value={checkpoint}
          onChange={setCheckpoint}
          start={project.root}
        />
      </label>
      {failed && (
        <p role="alert" className="m-0 text-poor">
          {failed}
        </p>
      )}
      {plan && (
        <>
          <label className="grid gap-1">
            <span className="text-dim">New set</span>
            <Input
              className="mono"
              aria-label="New set"
              spellCheck={false}
              value={name}
              aria-invalid={!!problem}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && void make()}
            />
            {problem && <span className="text-[11.5px] text-poor">{problem}</span>}
          </label>
          <ul aria-label="What the new set holds" className="m-0 grid list-none gap-1 p-0 text-dim">
            <li>
              <span className="mono text-text">{formatCount(plan.videos)}</span> {plan.videos === 1 ? "video" : "videos"},
              on {size(plan.frame[1])} frames with a {plan.crop[1]} px crop
            </li>
            <li className={plan.carry ? undefined : "text-warn"}>{carryText(plan)}</li>
            <li>Frame rates and timestamps come along. Nothing is predicted until you ask.</li>
          </ul>
        </>
      )}
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={closeNetworkDialog}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!plan || !!problem || !name || busy} onClick={() => void make()}>
          {busy ? "Making…" : "Make the set"}
        </Button>
      </div>
    </DialogContent>
  );
}

/** A new inference project's second question: the network, before its videos. */
function NewProjectNetwork() {
  const project = useApp((s) => s.project);
  const [checkpoint, setCheckpoint] = useState<string | null>(project?.checkpoints[0]?.path ?? null);
  if (!project) return null;
  const next = () => {
    if (!checkpoint) return;
    store(CHECKPOINT_KEY + project.root, checkpoint);
    closeNetworkDialog();
    startNewSet();
  };
  return (
    <DialogContent className="w-[min(420px,calc(100%-32px))]">
      <DialogTitle>Which network?</DialogTitle>
      <DialogDescription>
        The network that measures breathing in <b className="font-medium text-text">{project.name}</b>'s videos. Next:
        the videos.
      </DialogDescription>
      <CheckpointPicker checkpoints={project.checkpoints} value={checkpoint} onChange={setCheckpoint} start={project.root} />
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={closeNetworkDialog}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!checkpoint} onClick={next}>
          Choose the videos
        </Button>
      </div>
    </DialogContent>
  );
}

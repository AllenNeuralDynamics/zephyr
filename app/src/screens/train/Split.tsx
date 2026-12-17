// The Train path's Split step: a NEW experiment from a form (the open list's sessions
// into train / validation / test, by a draw in shares or by hand; seeds, epochs, steps,
// the machine), the project's experiments with what each has run, and any experiment as
// text (where every other training setting lives). The form never replaces an
// experiment; the text editor does, after asking.
import { Shuffle } from "lucide-react";
import { confirm } from "@/components/ConfirmDialog";
import { useCallback, useEffect, useState } from "react";
import { ExperimentDetail, ExperimentList } from "@/components/train/ExperimentList";
import { experimentSource } from "@/components/train/experimentSource";
import { Field, NumberInput, Select } from "@/components/train/Field";
import { SessionsTable } from "@/components/train/SessionsTable";
import {
  BOUNDS,
  experimentBody,
  formProblems,
  newForm,
  splitProblem,
  withGroups,
} from "@/components/train/splitForm";
import { ListEditor } from "@/components/ListEditor";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tooltip, WhyDisabled } from "@/components/ui/tooltip";
import { ApiError, errorText } from "@/lib/api";
import { getGroups } from "@/lib/api/lists";
import { autoSplit, createExperiment } from "@/lib/api/train";
import { refreshProject } from "@/lib/project";
import type { GroupsInfo } from "@/lib/types";
import { useApp } from "@/store";
import { currentList, useLists } from "@/stores/lists";
import { loadTrain, type SplitForm, useTrain } from "@/stores/train";

const DEVICES = [
  { value: "", label: "default" },
  { value: "cuda", label: "cuda" },
  { value: "cpu", label: "cpu" },
];
const PRECISIONS = [
  { value: "", label: "default" },
  { value: "bf16", label: "bf16" },
  { value: "fp16", label: "fp16" },
  { value: "off", label: "off" },
];

/** Open an experiment in the text editor (Split shows it). */
function editExperiment(name: string): void {
  useTrain.setState({ editing: name });
  const app = useApp.getState();
  if (app.screen !== "split") app.go("split");
}

export function Split() {
  const project = useApp((s) => s.project);
  const listName = useLists((s) => s.listName);
  const list = currentList(project, listName);
  const editing = useTrain((s) => s.editing);
  const experiments = useTrain((s) => s.experiments);
  const chosen = useTrain((s) => s.experiment);
  const form = useTrain((s) => s.form);
  const [groups, setGroups] = useState<GroupsInfo["groups"] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [taken, setTaken] = useState<string | null>(null);
  const [drawFailed, setDrawFailed] = useState<string | null>(null);
  const [busy, setBusy] = useState<null | "draw" | "write">(null);
  const [wrote, setWrote] = useState<string | null>(null);

  const setForm = useCallback((patch: Partial<SplitForm>) => {
    useTrain.setState((s) => (s.form ? { form: { ...s.form, ...patch } } : {}));
    setWrote(null);
  }, []);

  // The list's sessions, and the form for this list (kept while visiting other steps).
  useEffect(() => {
    if (!list) return;
    let live = true;
    setFailed(null);
    getGroups(list.name)
      .then((g) => {
        if (!live) return;
        const names = g.groups.map((x) => x.name);
        setGroups(g.groups);
        const now = useTrain.getState().form;
        useTrain.setState({ form: now && now.list === list.name ? withGroups(now, names) : newForm(list.name, names) });
      })
      .catch((e) => live && setFailed(errorText(e, "Could not read the list's sessions")));
    return () => {
      live = false;
    };
  }, [list?.name, list?.path]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (experiments === null) void loadTrain();
  }, [experiments]);

  if (editing) {
    const e = experiments?.find((x) => x.name === editing);
    return (
      <ListEditor
        source={experimentSource(editing, {
          runs: e?.runs.real ?? 0,
          onSaved: async () => {
            await loadTrain();
            await refreshProject();
          },
          onClose: () => useTrain.setState({ editing: null }),
        })}
      />
    );
  }

  const names = (experiments ?? []).map((e) => e.name);
  const problems = form ? formProblems(form, names) : {};
  const nameProblem = taken && form?.name === taken ? "An experiment of this name exists: choose another" : problems.name;
  const blocked = !form || Object.keys(problems).length > 0 || !!nameProblem || !!busy;
  const selected = (experiments ?? []).find((e) => e.name === chosen) ?? null;

  const draw = async () => {
    if (!form || splitProblem(form) || busy) return;
    setBusy("draw");
    setDrawFailed(null);
    try {
      const got = await autoSplit({ list: form.list, shares: form.shares, draw: form.draw });
      const sides = Object.fromEntries(
        Object.keys(form.sides).map((g) => [
          g,
          got.train.includes(g) ? "train" : got.val.includes(g) ? "val" : got.test.includes(g) ? "test" : null,
        ]),
      ) as SplitForm["sides"];
      const auto = /^split-\d+$/.test(form.name) || !form.name;
      setForm({ sides, ...(auto ? { name: got.name } : {}) });
    } catch (e) {
      setDrawFailed(errorText(e, "Could not draw the split"));
    } finally {
      setBusy(null);
    }
  };

  const write = async () => {
    if (!form || blocked) return;
    setBusy("write");
    setError(null);
    try {
      let made;
      try {
        made = await createExperiment(experimentBody(form));
      } catch (e) {
        if (!(e instanceof ApiError && e.reason === "no_validation")) throw e;
        const answer = await confirm({
          title: "No calibration will be made",
          detail:
            "No session stops training early, so the network gets no quality-control reference: Breathing will compare videos against each other only, and the onset threshold stays 0.5. Are you sure you want to continue?",
          confirmLabel: "Continue",
        });
        if (answer !== "confirm") return;
        made = await createExperiment({ ...experimentBody(form), confirm_no_validation: true });
      }
      useTrain.setState((s) => ({
        experiment: made.name,
        experiments: [...(s.experiments ?? []).filter((e) => e.name !== made.name), made],
        form: s.form ? { ...s.form, name: "" } : s.form,
      }));
      setWrote(made.name);
      await Promise.all([loadTrain(), refreshProject()]);
    } catch (e) {
      if (e instanceof ApiError && e.reason === "experiment_exists") setTaken(form.name);
      else setError(errorText(e, "Could not write the experiment"));
    } finally {
      setBusy(null);
    }
  };

  const why = !form ? null : nameProblem ?? problems.sides ?? problems.seeds ?? problems.epochs ?? problems.steps ?? problems.workers ?? null;

  return (
    <section className="grid h-full min-h-0 grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Split the sessions</BarTitle>
        {list && (
          <span className="mono min-w-0 truncate text-[11.5px] text-dim" title={list.path}>
            {list.name}.toml
          </span>
        )}
        {wrote && (
          <span role="status" className="text-[11.5px] whitespace-nowrap text-good">
            Wrote experiments/{wrote}.toml
          </span>
        )}
        <span className="flex-1" />
        <Tooltip content={why} side="bottom">
          <span tabIndex={blocked && why ? 0 : undefined} data-tour="split-write">
            <Button variant="primary" disabled={blocked} onClick={() => void write()}>
              {busy === "write" ? "Writing…" : "Write experiment"}
            </Button>
          </span>
        </Tooltip>
      </Bar>
      <div className="grid min-h-0 grid-cols-[minmax(0,1fr)_272px]">
        <div className="grid min-h-0 grid-rows-[auto_auto_minmax(0,1fr)_auto_auto] gap-2.5 p-3">
          {!list || failed ? (
            <p className="m-0 text-dim">{failed ?? "Open a clip list first"}</p>
          ) : !form || !groups ? (
            <p className="m-0 text-dim" aria-busy="true">
              Reading the sessions…
            </p>
          ) : (
            <>
              <div className="grid grid-cols-[minmax(160px,240px)_minmax(90px,140px)] items-start gap-3" data-tour="split-name">
                <Field label="Name" problem={form.name ? nameProblem : null}>
                  <Input
                    className="mono"
                    aria-label="Name"
                    placeholder="e.g. mouse-5-held-out"
                    spellCheck={false}
                    value={form.name}
                    aria-invalid={!!nameProblem && !!form.name}
                    onChange={(e) => setForm({ name: e.target.value.trim() })}
                  />
                </Field>
                <Field label="Seeds" problem={problems.seeds} title="One run per seed: 1, or 1, 2, 3">
                  <Input
                    className="mono"
                    aria-label="Seeds"
                    spellCheck={false}
                    value={form.seeds}
                    aria-invalid={!!problems.seeds}
                    onChange={(e) => setForm({ seeds: e.target.value })}
                  />
                </Field>
              </div>
              <div className="flex flex-wrap items-end gap-2" data-tour="split-shares">
                {(["Train", "Validation", "Test"] as const).map((label, k) => (
                  <Field key={label} label={`${label} %`} className="w-[78px]">
                    <NumberInput
                      label={`${label} share`}
                      min={0}
                      max={100}
                      value={form.shares[k]!}
                      onChange={(v) => {
                        const shares = [...form.shares] as SplitForm["shares"];
                        shares[k] = v ?? 0;
                        setForm({ shares });
                      }}
                    />
                  </Field>
                ))}
                <Field label="Draw" className="w-[78px]" title="Another number, another split">
                  <NumberInput
                    label="Draw"
                    min={BOUNDS.draw[0]}
                    max={BOUNDS.draw[1]}
                    value={form.draw}
                    onChange={(v) => setForm({ draw: v ?? 0 })}
                  />
                </Field>
                <WhyDisabled why={splitProblem(form)}>
                  <Button disabled={!!splitProblem(form) || !!busy} onClick={() => void draw()} title="Draw the sessions into these shares">
                    <Shuffle size={13} /> Draw
                  </Button>
                </WhyDisabled>
                <span className="pb-1.5 text-[11.5px] text-faint">or click the sides</span>
                {drawFailed && (
                  <span role="alert" className="pb-1.5 text-[11.5px] text-poor">
                    {drawFailed}
                  </span>
                )}
              </div>
              <SessionsTable form={form} groups={groups} onSide={(g, side) => setForm({ sides: { ...form.sides, [g]: side } })} />
              <div className="grid grid-cols-[repeat(5,minmax(0,1fr))] items-start gap-2" data-tour="split-training">
                <Field label="Epochs" problem={problems.epochs}>
                  <NumberInput
                    label="Epochs"
                    min={BOUNDS.epochs[0]}
                    max={BOUNDS.epochs[1]}
                    value={form.epochs}
                    invalid={!!problems.epochs}
                    onChange={(v) => setForm({ epochs: v ?? 0 })}
                  />
                </Field>
                <Field label="Steps per epoch" problem={problems.steps}>
                  <NumberInput
                    label="Steps per epoch"
                    min={BOUNDS.steps[0]}
                    max={BOUNDS.steps[1]}
                    value={form.steps}
                    invalid={!!problems.steps}
                    onChange={(v) => setForm({ steps: v ?? 0 })}
                  />
                </Field>
                <Field label="Device">
                  <Select label="Device" value={form.device} options={DEVICES} onChange={(v) => setForm({ device: v as SplitForm["device"] })} />
                </Field>
                <Field label="Precision">
                  <Select label="Precision" value={form.amp} options={PRECISIONS} onChange={(v) => setForm({ amp: v as SplitForm["amp"] })} />
                </Field>
                <Field label="Data workers" problem={problems.workers}>
                  <NumberInput
                    label="Data workers"
                    min={BOUNDS.workers[0]}
                    max={BOUNDS.workers[1]}
                    placeholder="default"
                    value={form.workers}
                    invalid={!!problems.workers}
                    onChange={(v) => setForm({ workers: v })}
                  />
                </Field>
              </div>
              {error ? (
                <pre
                  role="alert"
                  className="mono m-0 max-h-[96px] overflow-auto rounded-md border border-poor bg-panel p-2 text-[11.5px] whitespace-pre-wrap text-poor"
                >
                  {error}
                </pre>
              ) : (
                <span />
              )}
            </>
          )}
        </div>
        <aside aria-label="Experiments" data-tour="split-experiments" className="chrome grid min-h-0 grid-rows-[34px_minmax(0,1fr)_auto] border-l border-line bg-panel">
          <div className="flex items-center px-3 text-[11.5px] font-medium text-dim">Experiments</div>
          <div className="min-h-0 overflow-y-auto">
            {experiments === null ? (
              <p className="m-0 px-3 text-dim">…</p>
            ) : (
              <ExperimentList
                experiments={experiments}
                selected={selected?.name ?? null}
                onSelect={(name) => useTrain.setState({ experiment: name })}
                onEdit={editExperiment}
              />
            )}
          </div>
          {selected && (
            <div className="max-h-[260px] min-h-0 overflow-y-auto border-t border-line">
              <ExperimentDetail experiment={selected} />
            </div>
          )}
        </aside>
      </div>
    </section>
  );
}

// The Split form's rules: zephyr's own bounds (`app/train.py`'s NewExperiment, the Qt
// form's spin boxes) and the body `POST /train/experiments` takes.
import type { NewExperiment } from "@/lib/api/train";
import type { Side, SplitForm } from "@/stores/train";

/** An experiment's (and its fold's) name: `config.FOLD_NAME`. */
export const EXPERIMENT_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
/** `TrainParams`' defaults (the server leaves them out of the file). */
export const DEFAULT_EPOCHS = 200;
export const DEFAULT_STEPS = 200;
export const BOUNDS = {
  epochs: [1, 10000],
  steps: [1, 100000],
  workers: [0, 64],
  draw: [0, 99999],
  share: [0, 100],
} as const satisfies Record<string, readonly [number, number]>;

export const SIDES: { id: Side; label: string; short: string }[] = [
  { id: "train", label: "Train on", short: "Train" },
  { id: "val", label: "Stop early on", short: "Stop early" },
  { id: "test", label: "Test on", short: "Test" },
];

/** A fresh form for *list*: 60 / 20 / 20, draw 1, one seed, the defaults; no session placed. */
export function newForm(list: string, groups: readonly string[]): SplitForm {
  return {
    list,
    name: "",
    shares: [60, 20, 20],
    draw: 1,
    sides: Object.fromEntries(groups.map((g) => [g, null])),
    seeds: "1",
    epochs: DEFAULT_EPOCHS,
    steps: DEFAULT_STEPS,
    device: "",
    amp: "",
    workers: null,
  };
}

/** The form for *groups*: sessions no longer in the list dropped, new ones unplaced. */
export function withGroups(form: SplitForm, groups: readonly string[]): SplitForm {
  const sides = Object.fromEntries(groups.map((g) => [g, form.sides[g] ?? null]));
  const same = groups.length === Object.keys(form.sides).length && groups.every((g) => g in form.sides);
  return same ? form : { ...form, sides };
}

/** "1, 2 3" → [1, 2, 3]; null when a part is not a whole number or one repeats. */
export function parseSeeds(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean);
  if (!parts.length) return null;
  const seeds = parts.map((p) => (/^-?\d{1,9}$/.test(p) ? Number(p) : NaN));
  if (seeds.some((s) => !Number.isInteger(s))) return null;
  return new Set(seeds).size === seeds.length ? seeds : null;
}

const within = (v: number, [lo, hi]: readonly [number, number]) => Number.isInteger(v) && v >= lo && v <= hi;

/** The groups on one side, in the list's order. */
export function sideOf(form: SplitForm, side: Side): string[] {
  return Object.keys(form.sides).filter((g) => form.sides[g] === side);
}

export type FormProblems = Partial<Record<"name" | "sides" | "seeds" | "epochs" | "steps" | "workers" | "shares" | "draw", string>>;

/** What stops Write experiment, by field; empty when it may be sent. */
export function formProblems(form: SplitForm, taken: readonly string[]): FormProblems {
  const out: FormProblems = {};
  if (!form.name) out.name = "Give it a name";
  else if (!EXPERIMENT_NAME.test(form.name) || form.name.length > 64)
    out.name = "Letters, digits, '.', '_' or '-', starting with a letter or digit";
  else if (taken.includes(form.name)) out.name = "An experiment of this name exists: choose another";
  if (!sideOf(form, "train").length || !sideOf(form, "test").length) out.sides = "Train and test need a session each";
  if (!parseSeeds(form.seeds)) out.seeds = "Whole numbers, each once";
  if (!within(form.epochs, BOUNDS.epochs)) out.epochs = `${BOUNDS.epochs[0]} to ${BOUNDS.epochs[1].toLocaleString("en-US")}`;
  if (!within(form.steps, BOUNDS.steps)) out.steps = `${BOUNDS.steps[0]} to ${BOUNDS.steps[1].toLocaleString("en-US")}`;
  if (form.workers !== null && !within(form.workers, BOUNDS.workers)) out.workers = `${BOUNDS.workers[0]} to ${BOUNDS.workers[1]}`;
  return out;
}

/** Why Auto split cannot draw, or null (`split_groups`: train and test above 0). */
export function splitProblem(form: SplitForm): string | null {
  const [train, val, test] = form.shares;
  if (!form.shares.every((s) => within(s, BOUNDS.share))) return "Shares are 0 to 100";
  if (!(train > 0 && test > 0)) return "Train and test need a share above 0";
  if (!within(form.draw, BOUNDS.draw)) return `Draw is ${BOUNDS.draw[0]} to ${BOUNDS.draw[1].toLocaleString("en-US")}`;
  const wanted = [train, val, test].filter((s) => s > 0).length;
  if (Object.keys(form.sides).length < wanted) return `${Object.keys(form.sides).length} sessions cannot fill ${wanted} sides`;
  return null;
}

/** The body of `POST /train/experiments`. */
export function experimentBody(form: SplitForm): NewExperiment {
  return {
    name: form.name,
    list: form.list,
    train: sideOf(form, "train"),
    val: sideOf(form, "val"),
    test: sideOf(form, "test"),
    seeds: parseSeeds(form.seeds) ?? [1],
    epochs: form.epochs,
    steps_per_epoch: form.steps,
    ...(form.device ? { device: form.device } : {}),
    ...(form.amp ? { amp: form.amp } : {}),
    ...(form.workers !== null ? { num_workers: form.workers } : {}),
  };
}

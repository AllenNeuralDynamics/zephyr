// An experiment in the text editor (`ListEditor`): `experiments/<name>.toml`, replaced
// only when the user says so (`409 experiment_exists` until `replace`), saying first how
// many runs were trained from it.
import type { EditorSource } from "@/components/ListEditor";
import { readExperiment, saveExperiment } from "@/lib/api/train";
import type { ExperimentExistsAsk, ExperimentSaved } from "@/lib/types";

/** "2 runs trained from it", or null. */
export function runsNote(runs: number): string | null {
  return runs > 0 ? `${runs} ${runs === 1 ? "run" : "runs"} trained from it` : null;
}

export function experimentSource(
  name: string,
  {
    runs = 0,
    onSaved,
    onClose,
  }: { runs?: number; onSaved?: (saved: ExperimentSaved) => void | Promise<void>; onClose: () => void },
): EditorSource {
  return {
    key: `experiment:${name}`,
    title: "Edit the experiment",
    shown: `experiments/${name}.toml`,
    what: "experiment",
    read: () => readExperiment(name),
    save: (body) => saveExperiment(name, body),
    changed: "experiment_changed",
    replace: {
      reason: "experiment_exists",
      ask: (e) => {
        const trained = Number((e.body as ExperimentExistsAsk).runs ?? 0);
        return {
          title: `Replace experiments/${name}.toml?`,
          detail: trained
            ? `${trained} ${trained === 1 ? "run was" : "runs were"} trained from it; ${trained === 1 ? "it keeps its" : "they keep their"} own config.json. A new run uses the new text.`
            : "The file on the server is replaced by this text.",
          confirmLabel: "Replace it",
          danger: trained > 0,
        };
      },
    },
    onSaved: onSaved && ((saved) => onSaved(saved as unknown as ExperimentSaved)),
    onClose,
    closeTitle: "Back to the split",
    note: runsNote(runs),
  };
}

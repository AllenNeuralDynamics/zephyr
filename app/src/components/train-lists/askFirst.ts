// Changing a list's crop size or frame moves every crop placed: say what that undoes and
// ask once a visit to Snout. The server takes the change at once (every crop change is
// saved at once), so the asking is the client's.
import { confirm } from "@/components/ConfirmDialog";
import type { BoxSet } from "@/lib/types";
import { useTrain } from "@/stores/train";
import { useLists } from "@/stores/lists";
import { sizeText } from "@/lib/format";

export type Change = { kind: "size"; box: number } | { kind: "frame"; frame: [number, number] };

/** What a change of the crops undoes, in a line: what is cut again, what is trained already. */
function invalidates(set: BoxSet, change: Change, listPath: string | null): { title: string; detail: string } {
  const placed = set.videos.filter((v) => v.placed && !v.excluded).length;
  const crops = `${placed} placed ${placed === 1 ? "crop" : "crops"}`;
  const experiments = listPath ? (useTrain.getState().experiments ?? []).filter((e) => e.lists.includes(listPath)) : [];
  const trained = experiments.reduce((n, e) => n + e.runs.trained, 0);
  const after =
    " Frames already cut for training no longer match: they are cut again before the next run." +
    (trained ? ` The ${trained} ${trained === 1 ? "network" : "networks"} trained from this list keep their own crops.` : "");
  if (change.kind === "size") {
    return {
      title: `Make every crop ${change.box} px?`,
      detail: `${crops} ${placed === 1 ? "keeps its" : "keep their"} centre and change size.${after}`,
    };
  }
  const more = change.frame[0] > set.frame[0];
  return {
    title: `Change the frame to ${sizeText(change.frame)}?`,
    detail: `${crops} move with the image and keep their size, so each covers ${more ? "less" : "more"} of it.${after}`,
  };
}

/** True once the user agreed (or nothing is placed yet). */
export async function agreeToChange(set: BoxSet, change: Change, listPath: string | null): Promise<boolean> {
  const { resizeAgreed } = useLists.getState();
  if (resizeAgreed[set.name]) return true;
  if (!set.videos.some((v) => v.placed && !v.excluded)) return true;
  const { title, detail } = invalidates(set, change, listPath);
  const answer = await confirm({ title, detail, confirmLabel: change.kind === "size" ? "Resize" : "Change the frame" });
  if (answer !== "confirm") return false;
  useLists.setState((s) => ({ resizeAgreed: { ...s.resizeAgreed, [set.name]: true } }));
  return true;
}

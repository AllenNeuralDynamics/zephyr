// The Labels screen's keys and menu shortcuts.
//
//   Ctrl+S save · Ctrl+1/2/3 (or Alt+1/2/3: the browser keeps Ctrl+digits) the tabs ·
//   Ctrl+E cycle the mark · Ctrl+R toggle reviewed · Ctrl+Return apply to this clip ·
//   Ctrl+Alt+Return apply to the picked videos (Methods) · Ctrl+Shift+Return apply to
//   all · Ctrl+Z undo a span change · Ctrl+Shift+A add videos · Del remove videos ·
//   N / P next and previous video · and in the Editor: X / I a span's start then end at
//   the pointer, Shift+X delete the span at the pointer, arrows pan (half a window,
//   Shift a whole one), up / down zoom in and out by 1.5, Escape drops a span started.
//
// While a field is focused its keys are its own (`isTyping`); the way out is the
// field's: Enter commits, Escape reverts, both blur it (`leaveField`), and a press on
// the trace or overview blurs it too (`blurField`; its blur commits).
import { panBy, spanView } from "@/lib/trace";
import { isTyping } from "@/lib/utils";
import {
  applyMany,
  applyToClip,
  cycleMark,
  markSpan,
  removeSpanAt,
  removeVideos,
  save,
  setTab,
  step,
  toggleReviewed,
  undoSpan,
  useLabels,
  pointer,
  type LabelsTab,
} from "@/stores/labels";
import { cardDetector } from "./DetectorCard";
import { editorModel } from "./Editor";

const TABS: LabelsTab[] = ["editor", "methods", "selection"];

/** Handle a key press on the Labels screen; true when it was one of its keys. */
export function labelKey(e: KeyboardEvent, open: { addVideos: () => void }): boolean {
  if (e.target instanceof Element && e.target.closest("[role=dialog]")) return false;
  const s = useLabels.getState();
  if (!s.labels) return false;
  const ctrl = e.ctrlKey || e.metaKey;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const typing = isTyping(e);

  // Kept while typing in a field: save, and applying the detector being typed.
  if (ctrl && key === "s") return void save(), true;
  if (ctrl && key === "Enter") {
    const methods = s.tab === "methods";
    const card = cardDetector(s.labels.detectors, methods ? s.methodsCard : s.card);
    if (!card) return true;
    if (e.shiftKey) void applyMany(card, { all: true });
    else if (e.altKey && methods) void applyMany(card, { keys: s.methodsPicked });
    else if (methods) {
      if (s.videoKey) void applyMany(card, { keys: [s.videoKey] });
    } else applyToClip(card);
    return true;
  }
  if (typing) return false;
  if ((ctrl || e.altKey) && ["1", "2", "3"].includes(key)) return setTab(TABS[Number(key) - 1]!), true;
  if (ctrl && e.shiftKey && key === "a") return open.addVideos(), true;
  if (ctrl && !e.shiftKey && key === "e") return cycleMark(), true;
  if (ctrl && key === "r") return toggleReviewed(), true;
  if (ctrl && !e.shiftKey && key === "z") return void undoSpan(), true;
  if (ctrl || e.altKey) return false;
  if (key === "Delete") return void removeVideos(), true;
  // The table rows own their arrow keys while focused.
  const own = e.target instanceof Element && !!e.target.closest("[data-own-keys]");
  if (key === "n") return step(1), true;
  if (key === "p") return step(-1), true;
  if (s.tab !== "editor") return false;
  if (key === "x" && e.shiftKey) {
    if (pointer.t !== null) void removeSpanAt(pointer.t);
    return true;
  }
  if (key === "x") return markSpan("exclude"), true;
  if (key === "i") return markSpan("include"), true;
  if (key === "Escape" && s.pending) return useLabels.setState({ pending: null }), true;
  const model = editorModel.current;
  if (!model || own) return false;
  const { t0, t1 } = model.view;
  const w = t1 - t0;
  if (key === "ArrowRight" || key === "ArrowLeft") {
    model.setView(panBy(model.view, (key === "ArrowRight" ? 1 : -1) * w * (e.shiftKey ? 1 : 0.5), model.duration));
    return true;
  }
  if (key === "ArrowUp" || key === "ArrowDown") {
    model.setView(spanView(model.view, key === "ArrowUp" ? w / 1.5 : w * 1.5, model.duration));
    return true;
  }
  return false;
}

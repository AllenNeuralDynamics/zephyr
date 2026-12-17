// The keyboard-shortcuts sheet (`?`, Help > Keyboard shortcuts): each screen's keys, as
// its key handler reads them. A key added to a screen is added here too:
//   everywhere      components/shell/AppShell.tsx (L, ?), LogDrawer.tsx (Escape)
//   welcome         screens/Welcome.tsx
//   videos          screens/SetVideos.tsx, components/FileBrowser.tsx
//   snout           screens/Snout.tsx
//   review          screens/Review.tsx, components/SeekBar.tsx, trackPointer.ts
//   train-videos    components/train-lists/ListVideos.tsx
//   train-snout     screens/train/Snout.tsx
//   labels          components/labels/keys.ts
import type { Screen } from "@/store";
import type { ShortcutGroup } from "./types";

export const EVERYWHERE: ShortcutGroup = {
  title: "Everywhere",
  shortcuts: [
    { does: "Show or hide the log", keys: ["L"] },
    { does: "Close the log or a dialog", keys: ["Esc"] },
    { does: "These shortcuts", keys: ["?"] },
  ],
};

const folders: ShortcutGroup = {
  title: "Folders",
  shortcuts: [
    { does: "Move through the folder", keys: ["↑", "↓"] },
    { does: "First / last", keys: ["Home", "End"] },
    { does: "Open", keys: ["Enter"], mouse: "double-click" },
    { does: "Up a folder", keys: ["Backspace"] },
  ],
};

const selecting = (what: string): ShortcutGroup => ({
  title: `The ${what}'s videos`,
  shortcuts: [
    { does: "Select more", mouse: "Ctrl-click · Shift-click" },
    { does: "Select every video", keys: ["Ctrl+A"] },
    { does: "Clear the selection", keys: ["Esc"] },
    { does: `Take the selected out of the ${what}`, keys: ["Delete"] },
    { does: "Open a video", keys: ["Enter"], mouse: "double-click" },
  ],
});

const zoom: ShortcutGroup = {
  title: "View",
  shortcuts: [
    { does: "Zoom about the pointer", mouse: "wheel" },
    { does: "Pan", keys: ["Shift"], mouse: "wheel · drag" },
    { does: "Move the playhead", mouse: "click" },
    { does: "Zoom to a range", keys: ["Shift"], mouse: "drag" },
    { does: "Let the range go", keys: ["Esc"] },
    { does: "Show the whole video", mouse: "double-click" },
  ],
};

export const SHORTCUTS: Record<Screen, ShortcutGroup[]> = {
  welcome: [
    {
      title: "Start",
      shortcuts: [
        { does: "Move through the choices", keys: ["↑", "↓"] },
        { does: "Take the one chosen", keys: ["Enter"] },
      ],
    },
  ],
  videos: [folders, selecting("set")],
  snout: [
    {
      title: "Crops",
      shortcuts: [
        { does: "Place the crop", mouse: "click" },
        { does: "Nudge it 1 px (Shift: 10)", keys: ["←", "→", "↑", "↓"] },
        { does: "Remove it", keys: ["R"] },
        { does: "Place the rest for me", keys: ["A"] },
      ],
    },
    { title: "Videos", shortcuts: [{ does: "Next / previous video", keys: ["N", "P"] }] },
  ],
  review: [
    {
      title: "Play",
      shortcuts: [
        { does: "Play / pause", keys: ["Space"] },
        { does: "Next / previous video", keys: ["N", "P"] },
        { does: "Compare with known answers", keys: ["Q"] },
      ],
    },
    zoom,
    {
      title: "Whole-video bar (focused)",
      shortcuts: [
        { does: "Move a tenth (Shift: a window)", keys: ["←", "→"] },
        { does: "Start / end", keys: ["Home", "End"] },
        { does: "Halve / double the window", keys: ["+", "−"] },
      ],
    },
  ],
  "train-videos": [folders, selecting("list")],
  "train-snout": [
    {
      title: "Crops",
      shortcuts: [
        { does: "Place the crop", mouse: "click" },
        { does: "Nudge it 1 px (Shift: 10)", keys: ["←", "→", "↑", "↓"] },
        { does: "Smaller / larger crop", keys: ["[", "]"] },
        { does: "Copy the previous crop", keys: ["C"] },
        { does: "Remove the crop", keys: ["R"] },
        { does: "Exclude the recording", keys: ["X"] },
        { does: "Place the rest for me", keys: ["A"] },
      ],
    },
    {
      title: "Recordings",
      shortcuts: [
        { does: "Next / previous", keys: ["N", "P"] },
        { does: "Part 1 to 3", keys: ["1", "2", "3"] },
        { does: "This part's own crop", keys: ["O"] },
      ],
    },
  ],
  labels: [
    {
      title: "Mark the video",
      shortcuts: [
        { does: "Cycle the mark", keys: ["Ctrl+E"] },
        { does: "Reviewed", keys: ["Ctrl+R"] },
        { does: "Next / previous video", keys: ["N", "P"] },
        { does: "Remove the video (Methods, Selection: the picked)", keys: ["Delete"] },
        { does: "Add videos", keys: ["Ctrl+Shift+A"] },
      ],
    },
    {
      title: "Spans (Editor)",
      shortcuts: [
        { does: "Exclude span start / end", keys: ["X"] },
        { does: "Include span start / end", keys: ["I"] },
        { does: "Drop a started span", keys: ["Esc"] },
        { does: "Delete the span at the pointer", keys: ["Shift+X"], mouse: "right-click" },
        { does: "Undo a span change", keys: ["Ctrl+Z"] },
      ],
    },
    {
      title: "Detector",
      shortcuts: [
        { does: "Apply to this clip", keys: ["Ctrl+Enter"] },
        { does: "Apply to the picked videos (Methods)", keys: ["Ctrl+Alt+Enter"] },
        { does: "Apply to every video", keys: ["Ctrl+Shift+Enter"] },
      ],
    },
    {
      title: "View",
      shortcuts: [
        { does: "Zoom / pan", mouse: "wheel · Shift+wheel · drag" },
        { does: "Zoom to a range", keys: ["Shift"], mouse: "drag" },
        { does: "Pan half a window (Shift: one)", keys: ["←", "→"] },
        { does: "Zoom in / out", keys: ["↑", "↓"] },
        { does: "Editor / Methods / Selection", keys: ["Alt+1", "Alt+2", "Alt+3"] },
      ],
    },
    {
      title: "In a field (keys go to it while typing)",
      shortcuts: [
        { does: "Keep the value and leave the field", keys: ["Enter"], mouse: "click the trace" },
        { does: "Put the value back and leave the field", keys: ["Esc"] },
      ],
    },
    { title: "Save", shortcuts: [{ does: "Save the list", keys: ["Ctrl+S"] }] },
  ],
  split: [],
  run: [],
  results: [],
};

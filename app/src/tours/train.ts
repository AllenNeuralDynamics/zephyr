// The Train path's tours: Videos (a new clip list, or the open list's videos), Snout,
// Labels, Split, Train and Results. A stop whose anchor is not on screen is skipped.
// tours/anchors.test.ts checks each anchor exists in the source.
import { railStops } from "./measure";
import type { Tours } from "./types";

export const trainTours = {
  "train-videos": [
    ...railStops,
    {
      anchor: "train-new-folder",
      title: "Find your recordings",
      body: "Open the folder holding the videos, each with its breathing sensor file beside it.",
    },
    {
      anchor: "train-new-found",
      title: "Sessions and sensors",
      body: "How many videos, in how many sessions, and which have a sensor file. Other file names sets the name pattern, timestamps and breathing file when yours differ.",
    },
    {
      anchor: "train-new-frame",
      title: "Frame size",
      body: "The size every frame is shrunk to before the crop. Snout can change it later.",
    },
    {
      anchor: "train-new-make",
      title: "Make the list",
      body: "Name it and make the clip list. One frame of each video is read for the crops.",
    },
    {
      anchor: "train-list-videos",
      title: "The list's videos",
      body: "Click to select, Ctrl-click or Shift-click for more, Delete to take them out of the list. Double-click opens a video on Snout.",
    },
    {
      anchor: "train-list-check",
      title: "Check files",
      body: "Reads every file the list names and says what training would refuse, and why.",
    },
    {
      anchor: "train-list-edit",
      title: "Edit as text",
      body: "The clip list as text, every setting of every clip. It is checked before it is saved.",
    },
    {
      anchor: "train-list-add-data",
      title: "Add data",
      body: "One recording by its files, for names no pattern fits: the video, its session, its sensor file, and its timestamps file or frame rate. Give an existing session to keep recordings together when the sessions are split.",
    },
  ],
  "train-snout": [
    {
      anchor: "train-snout-frame",
      title: "Click the snout",
      body: "Click the snout to place this recording's crop. Arrow keys nudge it by 1 px, Shift+arrow by 10.",
    },
    {
      anchor: "train-snout-size",
      title: "Crop and frame size",
      body: "The crop's size ([ and ]) and the frame's, for the whole list. Changing them once crops are placed says what it undoes first.",
    },
    {
      anchor: "train-snout-tools",
      title: "This recording",
      body: "Copy the previous crop (C), remove it (R) or exclude the recording from training (X). A recording in parts can give a part its own crop (O).",
    },
    {
      anchor: "train-snout-strip",
      title: "Every recording",
      body: "Where each one stands at a glance. N and P move to the next and previous.",
    },
    {
      anchor: "train-snout-primary",
      title: "Place the rest",
      body: "Place the rest for me (A) matches the others to the crops you placed by hand. With every crop placed, Continue goes on.",
    },
  ],
  labels: [
    {
      anchor: "labels-tabs",
      title: "Three tabs",
      body: "Editor labels one video at a time. Methods and Selection run a detector or a mark on many videos. Alt+1, 2 and 3 switch tabs.",
    },
    {
      anchor: "labels-videos",
      title: "The videos",
      body: "Every video of the list with its mark. Click one to open it; N and P move to the next and previous.",
    },
    {
      anchor: "labels-tracks",
      title: "The tracks",
      body: "The raw and processed sensor signal, the rate and the amplitude, with the inhales and exhales found. Wheel zooms, drag pans, Shift+drag zooms to a range.",
    },
    {
      anchor: "labels-spans",
      title: "Spans",
      body: "Press X at the pointer to start an excluded span and X again to end it; I does the same for an included one. Shift+X or a right-click deletes a span, Ctrl+Z undoes.",
    },
    {
      anchor: "labels-mark",
      title: "Mark the video",
      body: "Exclude a video from training or include it, and mark it reviewed once checked. Ctrl+E cycles the mark, Ctrl+R toggles reviewed.",
    },
    {
      anchor: "labels-detector",
      title: "The detector",
      body: "Change a parameter and the detector runs on this video at once. Apply to this clip (Ctrl+Enter) runs it again.",
    },
    {
      anchor: "labels-save",
      title: "Save",
      body: "Nothing is written until you save (Ctrl+S): the marks, spans and detectors go into the clip list. Revert drops the unsaved changes.",
    },
  ],
  split: [
    {
      anchor: "split-name",
      title: "Name the experiment",
      body: "A name for the experiment, and its seeds: one run per seed.",
    },
    {
      anchor: "split-shares",
      title: "Split the sessions",
      body: "Choose the train, validation and test shares, then Draw. Another draw number gives another split.",
    },
    {
      anchor: "split-sessions",
      title: "Or by hand",
      body: "Click a session's side to move it there. A session stays whole, so no recording is on two sides.",
    },
    {
      anchor: "split-training",
      title: "How long, and where",
      body: "The epochs, steps per epoch, device, precision and data workers of each run.",
    },
    {
      anchor: "split-write",
      title: "Write the experiment",
      body: "Writes the experiment into the project's experiments folder. An existing one is never replaced from here.",
    },
    {
      anchor: "split-experiments",
      title: "Experiments",
      body: "The project's experiments. Pick one to see it, or edit it as text for every setting.",
    },
  ],
  run: [
    {
      anchor: "run-experiment",
      title: "Choose the experiment",
      body: "The experiment to train, as written on Split.",
    },
    {
      anchor: "run-plan",
      title: "What will run",
      body: "Its runs, epochs and device, and whether the feature cache still needs writing and how much space that takes.",
    },
    {
      anchor: "run-start",
      title: "Smoke test, then run",
      body: "A smoke test runs two steps into its own folder to check everything works end to end. Run trains for real; anything it needs to ask is asked here.",
    },
    {
      anchor: "run-advanced",
      title: "Advanced",
      body: "Validation snippets, device and precision for the next run.",
    },
    {
      anchor: "run-runs",
      title: "Runs",
      body: "The experiment's runs. Pick one to follow its curves.",
    },
    {
      anchor: "run-views",
      title: "Curves and snippets",
      body: "The losses and scores per epoch, and the validation snippets the run shows as it trains.",
    },
  ],
  results: [
    {
      anchor: "results-runs",
      title: "Runs",
      body: "Every run of the project, then the smoke tests. Open a run folder from elsewhere to read it without writing to it.",
    },
    {
      anchor: "results-views",
      title: "Scores",
      body: "Test groups and Clips show the scores; Training shows the curves. Pick a clip to see its predicted trace against its sensor.",
    },
    {
      anchor: "results-score",
      title: "Score",
      body: "Score the run's test groups, or score it on another clip list.",
    },
    {
      anchor: "results-use",
      title: "Use this network",
      body: "Hand the network to the Measure path: measure new videos with it, or make a new set of an existing set's videos.",
    },
  ],
} satisfies Tours;

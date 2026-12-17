// The Measure path's tours: Videos (choosing a folder, or a set's videos), Snout and
// Breathing. A stop whose anchor is not on screen is skipped, so the Videos tour covers
// both of its modes. tours/anchors.test.ts checks each anchor exists in the source.
import type { TourStop, Tours } from "./types";

/** The rail and the path switch, the first stops of each path's first screen. */
export const railStops: TourStop[] = [
  {
    anchor: "steps",
    title: "Your steps",
    body: "Each step gets a check once it is done. Click a step you have reached to go back to it.",
  },
  {
    anchor: "path-switch",
    title: "Measure or train",
    body: "Switch between measuring with a network and training one. Each path picks up where you left it.",
  },
];

export const measureTours = {
  videos: [
    ...railStops,
    {
      anchor: "videos-folder",
      title: "Find your videos",
      body: "Browse the server's folders. The videos in the folder you open are counted on the right.",
    },
    {
      anchor: "videos-found",
      title: "Check what was found",
      body: "How many videos match and which lack a timestamps file. Without one, give the frame rate they were recorded at.",
    },
    {
      anchor: "videos-network",
      title: "Choose the network",
      body: "The network that measures the breathing: a run trained in this project, or a checkpoint file on the server.",
    },
    {
      anchor: "videos-use",
      title: "Make the set",
      body: "Make a set of these videos, then place the snout crop on the next step.",
    },
    {
      anchor: "videos-set",
      title: "The set's videos",
      body: "Click to select, Ctrl-click or Shift-click for more, Ctrl+A for all. Double-click or Enter opens a video on its step.",
    },
    {
      anchor: "videos-view",
      title: "Thumbnails or a list",
      body: "The list adds each video's length, frame rate, timestamps, crop and prediction.",
    },
    {
      anchor: "videos-edit",
      title: "Change the set",
      body: "Edit the set's list of videos as text, or add videos from another folder. Removing a video from the set never deletes its file.",
    },
    {
      anchor: "videos-add-data",
      title: "Add data",
      body: "One video by its files, whatever its name: the video, then its timestamps file or its frame rate. A rate read from the file is only a suggestion to check.",
    },
  ],
  snout: [
    {
      anchor: "snout-frame",
      title: "Click the snout",
      body: "Click the snout to centre the crop there; its size is the network's. Arrow keys nudge it by 1 px, Shift+arrow by 10.",
    },
    {
      anchor: "snout-strip",
      title: "Every video",
      body: "Green: placed by you; amber: placed automatically, worth a look; grey: still to place. N and P move to the next and previous video.",
    },
    {
      anchor: "snout-primary",
      title: "Place the rest, then predict",
      body: "Once you have placed a few, Place the rest for me (A) matches the others to them. With every crop placed, this button predicts the breathing.",
    },
    {
      anchor: "snout-advanced",
      title: "Advanced",
      body: "The onset threshold and the device for this prediction, kept for this session only.",
    },
    {
      anchor: "snout-settings",
      title: "Video settings",
      body: "The input scale and frame rate of this video, or of the selected videos with it.",
    },
  ],
  review: [
    {
      anchor: "review-tracks",
      title: "The breathing over time",
      body: "The trace, the inhales, the rate and a quality score on one time axis. Wheel zooms, drag pans, Shift+drag zooms to a range, double-click shows it all.",
    },
    {
      anchor: "review-chips",
      title: "Choose the tracks",
      body: "Show or hide the onset, rate and quality tracks, and mark the network's inhales or the trace's peaks. Rate and quality are bins, one per window: hover one for its span and value.",
    },
    {
      anchor: "review-overview",
      title: "Choose what you see",
      body: "This is the whole video. Drag across it to pick a window, drag the box to move it, or drag its edges to resize it.",
    },
    {
      anchor: "review-window",
      title: "Window length",
      body: "Type a length in seconds and press Enter, or pick a preset from 1 s to the whole video.",
    },
    {
      anchor: "review-compare",
      title: "Compare with known answers",
      body: "Q opens this video's quality scores beside those of videos with a known answer. The list on the left counts each video's windows beyond the good range.",
    },
    {
      anchor: "review-outputs",
      title: "The output folder",
      body: "See the files written for this set on the server. Export downloads the predictions as a zip.",
    },
  ],
} satisfies Tours;

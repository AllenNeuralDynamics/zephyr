// The start screen's tour (screens/Welcome.tsx). The anchors are `data-tour` attributes
// on the screen's elements; tours/anchors.test.ts checks each one exists.
import type { Tours } from "./types";

export const startTours = {
  welcome: [
    {
      anchor: "start-measure",
      title: "Measure breathing",
      body: "Measure the breathing in your videos with a network you already have. It opens your project, or asks you for one.",
    },
    {
      anchor: "start-new",
      title: "A new project",
      body: "Choose a folder for a new project, then the network, then the videos.",
    },
    {
      anchor: "start-train",
      title: "Train your own network",
      body: "Train a network on your setup. It needs recordings with a breathing sensor file beside each video.",
    },
    {
      anchor: "start-recent",
      title: "Pick up where you left off",
      body: "Your last projects, newest first. Click one to open it.",
    },
    {
      anchor: "start-open",
      title: "Open any project",
      body: "Choose a project folder on the server. A folder that is not a project yet can be made one.",
    },
    {
      anchor: "help-menu",
      title: "Help is always here",
      body: "Replay a screen's tour, restart them all, or see the keyboard shortcuts. Press ? on any screen for its keys.",
    },
  ],
} satisfies Tours;

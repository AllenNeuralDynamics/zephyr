import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { useApp } from "@/store";
import { StepRail } from "./StepRail";

const marks = () =>
  screen.getAllByRole("button").map((b) => [b.textContent, b.getAttribute("data-mark"), (b as HTMLButtonElement).disabled]);

describe("StepRail", () => {
  it("marks steps from store state and lets you go back to a done step", () => {
    useApp.setState({
      project: { root: "/p", name: "p", checkpoints: [], sets: [{ name: "s", videos: 5, placed: 3, predicted: 0, checkpoint: null }], lists: [], experiments: [] },
      setName: "s",
      screen: "snout",
    });
    render(<StepRail />);
    expect(marks()).toEqual([
      ["Videos", "done", false],
      ["2Snout", "now", true],
      ["3Breathing", "todo", true],
    ]);
    fireEvent.click(screen.getByText("Videos"));
    expect(useApp.getState().screen).toBe("videos");
    expect(marks()[0]?.[1]).toBe("now");
  });

  it("keeps Snout and Breathing open when a video is added to a predicted set", () => {
    useApp.setState({
      project: { root: "/p", name: "p", checkpoints: [], sets: [{ name: "s", videos: 4, placed: 3, predicted: 3, checkpoint: null }], lists: [], experiments: [] },
      setName: "s",
      screen: "videos",
    });
    render(<StepRail />);
    expect(marks()).toEqual([
      ["1Videos", "now", true],
      ["2Snout", "todo", false],
      ["3Breathing", "todo", false],
    ]);
    fireEvent.click(screen.getByText("Breathing"));
    expect(useApp.getState().screen).toBe("review");
  });
});

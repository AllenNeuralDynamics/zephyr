import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { useApp } from "@/store";

describe("Welcome", () => {
  it("opens a folder, asks to make it a project, then opens it", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("Measure breathing in my videos"));
    expect(await screen.findByText("Choose a project folder")).toBeTruthy();

    const field = screen.getByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/projects/new-study" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByText("Empty folder");
    fireEvent.click(screen.getByRole("button", { name: "Open" }));

    expect(await screen.findByText("Make this folder a zephyr project?")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Make project" }));
    await waitFor(() => expect(useApp.getState().project?.name).toBe("new-study"));
    expect(useApp.getState().screen).toBe("videos");
    expect(screen.getByRole("navigation", { name: "Steps" })).toBeTruthy();
  });

  it("opens a recent project at the step its set was left on", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("df-side-camera"));
    await waitFor(() => expect(useApp.getState().screen).toBe("snout"));
    expect(useApp.getState().setName).toBe("2024-06");
  });

  it("with a project open already, Measure picks its set up where it was left", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("df-side-camera"));
    await waitFor(() => expect(useApp.getState().screen).toBe("snout"));
    useApp.getState().go("welcome");
    fireEvent.click(await screen.findByText("Measure breathing in my videos"));
    await waitFor(() => expect(useApp.getState().screen).toBe("snout"));
  });

  it("shows the token page when the server refuses the token", async () => {
    const { setToken } = await import("@/lib/api");
    setToken("wrong");
    render(<AppShell />);
    expect(await screen.findByText(/printed/)).toBeTruthy();
  });
});

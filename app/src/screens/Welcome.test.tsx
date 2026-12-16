import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { mockState } from "@/test/setup";
import { useApp } from "@/store";
import { useLists } from "@/stores/lists";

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

  it("lists up to five recent projects under Resume, with their folder and when they were opened", async () => {
    mockState.recent = [
      ...mockState.recent,
      { path: "/home/ana/extra/sixth", name: "sixth", opened: null },
    ];
    render(<AppShell />);
    const group = await screen.findByRole("group", { name: "Resume a project" });
    const rows = within(group).getAllByRole("button");
    expect(rows).toHaveLength(5);
    expect(rows[0]!.textContent).toBe("df-side-camera/home/ana/projectstoday");
    expect(rows[1]!.textContent).toContain("yesterday");
    expect(rows[2]!.textContent).toContain("3 days ago");
    expect(rows[4]!.textContent).toBe("side-camera-2024/home/ana/old"); // never opened: no time
    expect(screen.queryByText("sixth")).toBeNull();
    expect(screen.queryByText("Recent")).toBeNull();
  });

  it("without recent projects, shows no Resume group; Open a project asks for a folder", async () => {
    mockState.recent = [];
    render(<AppShell />);
    fireEvent.click(await screen.findByText("Open a project…"));
    expect(await screen.findByText("Choose a project folder")).toBeTruthy();
    expect(screen.queryByText("Resume a project")).toBeNull();
  });

  it("moves through every entry with the arrow keys, recent projects included, and Enter takes one", async () => {
    render(<AppShell />);
    await screen.findByText("df-side-camera");
    const order: string[] = [];
    for (let i = 0; i < 10; i++) {
      fireEvent.keyDown(document.activeElement ?? window, { key: "ArrowDown" });
      order.push((document.activeElement?.textContent ?? "").slice(0, 18));
    }
    expect(order).toEqual([
      "Measure breathing ",
      "New inference proj",
      "Train a network on",
      "df-side-camera/hom",
      "mouse-breathing/ho",
      "front-camera-pilot",
      "zephyr-app-scratch",
      "side-camera-2024/h",
      "Open a project…Cho",
      "Open a project…Cho", // stays on the last
    ]);
    for (let i = 0; i < 5; i++) fireEvent.keyDown(document.activeElement!, { key: "ArrowUp" }); // from the last
    expect(document.activeElement?.textContent).toContain("df-side-camera");
    fireEvent.click(document.activeElement!); // Enter on a focused button clicks it
    await waitFor(() => expect(useApp.getState().screen).toBe("snout"));
  });

  it("shows the token page when the server refuses the token", async () => {
    const { setToken } = await import("@/lib/api");
    setToken("wrong");
    render(<AppShell />);
    expect(await screen.findByText(/printed/)).toBeTruthy();
  });

  it("Train a network: chooses a project, then opens its clip list on the Train path's Videos", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("Train a network on my setup"));
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/projects/df-side-camera" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByText("predictions");
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    await waitFor(() => expect(useApp.getState().screen).toBe("train-videos"));
    expect(screen.getByRole("tab", { name: "Train" }).getAttribute("aria-selected")).toBe("true");
    expect(await screen.findByRole("heading", { name: "Videos in this list" })).toBeTruthy();
    expect(screen.getByText("/ sessions-2024-05")).toBeTruthy();
  });

  it("Train a network in a project without a clip list: the new-list flow", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("Train a network on my setup"));
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/projects/mouse-breathing" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByText("experiments");
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    await waitFor(() => expect(useApp.getState().screen).toBe("train-videos"));
    expect(useLists.getState().newList).toBe(true);
  });
});

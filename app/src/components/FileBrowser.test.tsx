import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FileBrowser, FolderView } from "./FileBrowser";

const names = () => screen.getAllByRole("option").map((o) => o.textContent);

describe("FolderView", () => {
  it("starts at home, lists dirs first, and moves with the keyboard", async () => {
    const onFolder = vi.fn();
    render(<FolderView mode="folder" onFolder={onFolder} />);
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("/home/ana"));
    expect(names()[0]).toBe("models");
    expect(names().at(-1)).toContain("notes.txt");

    const list = screen.getByRole("listbox");
    fireEvent.keyDown(list, { key: "ArrowDown" });
    fireEvent.keyDown(list, { key: "ArrowDown" });
    expect(screen.getByRole("option", { selected: true }).textContent).toBe("projects");
    fireEvent.keyDown(list, { key: "Enter" });
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("/home/ana/projects"));

    fireEvent.keyDown(list, { key: "Backspace" });
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("/home/ana"));
    // Going up highlights the folder you came from.
    expect(screen.getByRole("option", { selected: true }).textContent).toBe("projects");
  });

  it("goes where the path field says, and shows the server's refusal", async () => {
    const onFolder = vi.fn();
    render(<FolderView mode="folder" onFolder={onFolder} />);
    await waitFor(() => expect(onFolder).toHaveBeenCalled());
    const field = screen.getByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("/home/ana/videos"));
    fireEvent.change(field, { target: { value: "../etc" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(await screen.findByText("Paths must be absolute")).toBeTruthy();
  });

  it("in checkpoint mode, Enter on a .pt chooses it", async () => {
    const onChoose = vi.fn();
    render(<FolderView mode="checkpoint" start="/home/ana/models" onChoose={onChoose} />);
    await screen.findByText("side-camera-v3.pt");
    const list = screen.getByRole("listbox");
    fireEvent.keyDown(list, { key: "ArrowDown" });
    fireEvent.keyDown(list, { key: "Enter" });
    expect(onChoose).toHaveBeenCalledWith("/home/ana/models/side-camera-v3.pt");
  });
});

describe("FileBrowser", () => {
  it("chooses the folder shown", async () => {
    const onChoose = vi.fn();
    render(
      <FileBrowser open onOpenChange={() => {}} mode="folder" title="Choose a project folder" start="/home/ana/projects" onChoose={onChoose} />,
    );
    await screen.findByText("df-side-camera");
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    expect(onChoose).toHaveBeenCalledWith("/home/ana/projects");
  });
});

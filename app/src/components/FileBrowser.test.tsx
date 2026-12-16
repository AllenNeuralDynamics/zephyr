import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { http, HttpResponse } from "msw";
import type { Listing } from "@/lib/types";
import { server } from "@/test/setup";
import { FileBrowser, FolderView, MAX_ROWS } from "./FileBrowser";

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

  it("reaches another drive from the first crumb when the server has several", async () => {
    const listings: Record<string, Listing> = {
      "C:/Users/ana": { path: "C:/Users/ana", parent: "C:/Users", entries: [], roots: ["C:/", "D:/"] },
      "D:/": {
        path: "D:/",
        parent: null,
        entries: [{ name: "videos", path: "D:/videos", kind: "dir", size: null }],
        roots: ["C:/", "D:/"],
      },
    };
    server.use(
      http.get("*/api/files", ({ request }) => {
        const path = new URL(request.url).searchParams.get("path") ?? "C:/Users/ana";
        return HttpResponse.json(listings[path]);
      }),
    );
    const onFolder = vi.fn();
    render(<FolderView mode="folder" onFolder={onFolder} />);
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("C:/Users/ana"));
    const drive = screen.getByTitle("Another drive");
    fireEvent.pointerDown(drive, { button: 0, ctrlKey: false, pointerType: "mouse" });
    fireEvent.click(await screen.findByRole("menuitem", { name: "D:" }));
    await waitFor(() => expect(onFolder).toHaveBeenLastCalledWith("D:/"));
    expect(names()).toEqual(["videos"]);
  });

  it("lists only the kinds asked for, and draws a large folder's first rows only", async () => {
    const onFolder = vi.fn();
    render(<FolderView mode="folder" kinds={["dir", "video"]} start="/home/ana/videos/all-sessions" onFolder={onFolder} />);
    await waitFor(() => expect(onFolder).toHaveBeenCalledWith("/home/ana/videos/all-sessions"));
    const shown = names();
    expect(shown).toHaveLength(MAX_ROWS);
    expect(shown.every((n) => n?.includes(".mp4"))).toBe(true);
    expect(screen.getByText("more", { exact: false }).textContent).toBe(`and ${(3312 - MAX_ROWS).toLocaleString("en-US")} more`);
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

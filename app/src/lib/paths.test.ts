import { describe, expect, it } from "vitest";
import { baseName, checkpointLabel, crumbs, formatBytes } from "./paths";

describe("crumbs", () => {
  it("splits a POSIX path", () => {
    expect(crumbs("/home/ana/videos")).toEqual([
      { label: "/", path: "/" },
      { label: "home", path: "/home" },
      { label: "ana", path: "/home/ana" },
      { label: "videos", path: "/home/ana/videos" },
    ]);
  });

  it("splits a Windows path with forward slashes", () => {
    expect(crumbs("C:/Users/ana")).toEqual([
      { label: "C:", path: "C:/" },
      { label: "Users", path: "C:/Users" },
      { label: "ana", path: "C:/Users/ana" },
    ]);
  });

  it("gives the root alone", () => {
    expect(crumbs("/")).toEqual([{ label: "/", path: "/" }]);
    expect(crumbs("")).toEqual([]);
  });
});

describe("baseName and formatBytes", () => {
  it("work", () => {
    expect(baseName("/a/b/c/")).toBe("c");
    expect(formatBytes(1.2e9)).toBe("1.2 GB");
    expect(formatBytes(212e9)).toBe("212 GB");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(null)).toBe("");
  });
});

describe("checkpointLabel", () => {
  it("names a best.pt by its last three folders", () => {
    expect(checkpointLabel("D:/runs/all-cameras/cv_0/seed-17/best.pt")).toBe("all-cameras / cv_0 / seed-17");
    expect(checkpointLabel("/data/run/best.pt")).toBe("data / run");
    expect(checkpointLabel("C:/best.pt")).toBe("best.pt");
  });

  it("keeps a file's own name after two folders", () => {
    expect(checkpointLabel("/home/ana/models/side-camera-v3.pt")).toBe("ana / models / side-camera-v3.pt");
  });
});

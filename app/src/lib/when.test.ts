import { describe, expect, it } from "vitest";
import { parentFolder, relativeDay } from "./when";

describe("relativeDay", () => {
  const now = new Date(2026, 11, 16, 9, 30);
  const daysAgo = (d: number, hour = 12) => new Date(2026, 11, 16 - d, hour).toISOString();

  it("counts calendar days on this computer's clock", () => {
    expect(relativeDay(daysAgo(0, 8), now)).toBe("today");
    expect(relativeDay(daysAgo(1, 23), now)).toBe("yesterday");
    expect(relativeDay(daysAgo(3), now)).toBe("3 days ago");
    expect(relativeDay(daysAgo(9), now)).toBe("last week");
    expect(relativeDay(daysAgo(20), now)).toBe("2 weeks ago");
    expect(relativeDay(daysAgo(40), now)).toBe("last month");
    expect(relativeDay(daysAgo(150), now)).toBe("5 months ago");
    expect(relativeDay(daysAgo(400), now)).toBe("last year");
    expect(relativeDay(daysAgo(800), now)).toBe("2 years ago");
  });

  it("says nothing without a time, and today for one ahead of this clock", () => {
    expect(relativeDay(null, now)).toBe("");
    expect(relativeDay("not a time", now)).toBe("");
    expect(relativeDay(daysAgo(-1), now)).toBe("today");
  });
});

describe("parentFolder", () => {
  it("names the folder holding a project", () => {
    expect(parentFolder("D:/projects/df-side-camera")).toBe("D:/projects");
    expect(parentFolder("D:/df-side-camera/")).toBe("D:/");
    expect(parentFolder("/home/ana/p")).toBe("/home/ana");
    expect(parentFolder("/p")).toBe("/");
  });
});

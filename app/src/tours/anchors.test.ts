// Every stop of every tour points at an anchor that exists in the source: a
// `data-tour="name"` attribute, or a `tour="name"` prop a component turns into one.
import { describe, expect, it } from "vitest";
import { SCREEN_NAMES, TOURS } from "./index";

const sources = import.meta.glob(["../**/*.tsx", "!../**/*.test.tsx"], {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

const anchors = new Set(
  Object.values(sources).flatMap((text) => [...text.matchAll(/\b(?:data-tour|tour)="([a-z0-9-]+)"/g)].map((m) => m[1]!)),
);

describe("tour anchors", () => {
  it("reads the app's components", () => {
    expect(Object.keys(sources).length).toBeGreaterThan(50);
  });

  for (const [screen, stops] of Object.entries(TOURS)) {
    it(`${screen}: every stop's anchor is in the source`, () => {
      const missing = stops.map((s) => s.anchor).filter((a) => !anchors.has(a));
      expect(missing).toEqual([]);
    });
  }

  it("every screen has a tour of three stops or more, each one to three sentences, never a verdict", () => {
    for (const screen of Object.keys(SCREEN_NAMES)) {
      const stops = TOURS[screen as keyof typeof TOURS];
      expect(stops.length, screen).toBeGreaterThanOrEqual(3);
      for (const s of stops) {
        expect(s.body.split(/(?<=[.!?])\s/).length, s.anchor).toBeLessThanOrEqual(3);
        expect(`${s.title} ${s.body}`, s.anchor).not.toMatch(/\b(reliable|unreliable|pass(es|ed)?|fail(s|ed)?)\b/i);
      }
    }
  });
});

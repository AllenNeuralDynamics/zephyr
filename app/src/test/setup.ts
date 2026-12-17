import { cleanup, configure } from "@testing-library/react";
import { setupServer } from "msw/node";
import { afterAll, afterEach, beforeAll, beforeEach } from "vitest";
import { setToken } from "@/lib/api";
import { createHandlers, MockState } from "@/mocks/handlers";
import { useApp } from "@/store";
import { useLabels } from "@/stores/labels";
import { useLists } from "@/stores/lists";
import { useTour } from "@/stores/tour";
import { useTrain } from "@/stores/train";

export let mockState = new MockState();
export const server = setupServer();

// findBy* and waitFor give up after 1 s by default; a loaded machine renders the
// screens' flows slower than that. A missing element still fails, at 5 s.
configure({ asyncUtilTimeout: 5000 });

const initial = useApp.getState();
const initialStores = [useLists, useLabels, useTrain, useTour].map((store) => [store, store.getState()] as const);

beforeAll(() => server.listen({ onUnhandledFrame: "error" }));

beforeEach(() => {
  mockState = new MockState();
  // Past the first launch, the tours not starting by themselves (Tour.test.tsx turns them on).
  mockState.tours = { offered: true, auto: false, seen: [] };
  server.resetHandlers(...createHandlers(mockState));
  setToken(mockState.token);
  localStorage.clear();
  useApp.setState(initial, true);
  for (const [store, state] of initialStores) (store.setState as (s: unknown, replace: true) => void)(state, true);
});

afterEach(() => cleanup());

afterAll(() => {
  for (const job of mockState.jobs) job.cancel();
  server.close();
});

// jsdom lacks these; Radix uses them.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
Element.prototype.scrollIntoView ??= function () {};
// uPlot reads the pixel ratio through matchMedia when it is imported.
window.matchMedia ??= (query: string) =>
  ({
    matches: false,
    media: query,
    onchange: null,
    addListener() {},
    removeListener() {},
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent: () => false,
  }) as MediaQueryList;
Element.prototype.hasPointerCapture ??= () => false;
// CodeMirror measures text through Range rectangles, which jsdom does not lay out.
const noRects = () => Object.assign([], { item: () => null }) as unknown as DOMRectList;
Range.prototype.getClientRects ??= noRects;
Range.prototype.getBoundingClientRect ??= () => new DOMRect();
Element.prototype.setPointerCapture ??= () => {};
Element.prototype.releasePointerCapture ??= () => {};

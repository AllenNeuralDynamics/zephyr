import { cleanup } from "@testing-library/react";
import { setupServer } from "msw/node";
import { afterAll, afterEach, beforeAll, beforeEach } from "vitest";
import { setToken } from "@/lib/api";
import { createHandlers, MockState } from "@/mocks/handlers";
import { useApp } from "@/store";

export let mockState = new MockState();
export const server = setupServer();

const initial = useApp.getState();

beforeAll(() => server.listen({ onUnhandledFrame: "error" }));

beforeEach(() => {
  mockState = new MockState();
  server.resetHandlers(...createHandlers(mockState));
  setToken(mockState.token);
  useApp.setState(initial, true);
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
Element.prototype.hasPointerCapture ??= () => false;

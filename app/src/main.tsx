import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./index.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { AppShell } from "./components/shell/AppShell";
import { initToken } from "./lib/api";

async function start() {
  if (import.meta.env.VITE_MOCK === "1") {
    const { startMock } = await import("./mocks/browser");
    await startMock();
  }
  initToken();
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <AppShell />
    </StrictMode>,
  );
}

void start();

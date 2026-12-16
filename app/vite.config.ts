/// <reference types="vitest/config" />
import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { msw } from "msw/vite";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  // `--mode mock` (or VITE_MOCK=1) serves the MSW worker and turns the mock server on.
  const mock = loadEnv(mode, process.cwd(), "VITE_").VITE_MOCK === "1" || process.env.VITE_MOCK === "1";
  return {
    plugins: [react(), tailwindcss(), ...(mock ? [msw({ mode: "worker-only" })] : [])],
    define: mock ? { "import.meta.env.VITE_MOCK": JSON.stringify("1") } : {},
    resolve: {
      alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
    },
    build: {
      outDir: mock ? "dist-mock" : "../packages/zephyr/src/zephyr/app/static",
      emptyOutDir: true,
    },
    server: {
      host: "127.0.0.1",
      proxy: { "/api": "http://127.0.0.1:8000" },
    },
    preview: { host: "127.0.0.1" },
    test: {
      environment: "jsdom",
      globals: true,
      setupFiles: ["./src/test/setup.ts"],
      css: false,
    },
  };
});

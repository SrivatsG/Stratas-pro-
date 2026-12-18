import { defineConfig } from "@playwright/test";

// End-to-end checks against the running stack. Start it first:
//   pbapi seed-demo && pbapi serve            (API on :8000, demo workspace seeded)
//   npm --prefix apps/web run dev -- -p 3100  (web on :3100)
// E2E_CHANNEL picks the browser (default: installed Edge, which can play the H.264 sample footage).
export default defineConfig({
  testDir: "./e2e",
  testMatch: /.*\.spec\.ts/,
  timeout: 90_000,
  expect: { timeout: 15_000 },
  workers: 1,
  reporter: [["list"]],
  outputDir: "./e2e/.results",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3100",
    channel: process.env.E2E_CHANNEL ?? "msedge",
    viewport: { width: 1440, height: 900 },
    screenshot: "only-on-failure",
  },
});

/**
 * Keep-alive visitor for Streamlit Community Cloud.
 *
 * Streamlit counts a "visit" as a real browser session (websocket), not a
 * plain HTTP GET, so we load the page with headless Chromium. The sleep page
 * and the app are both rendered by JavaScript after the HTML loads, so we poll
 * every frame until we see either the wake button or the app's own title.
 * If we see neither, the run fails, so a broken keep-alive shows up red.
 */
const { chromium } = require("playwright");

const APP_URL = process.env.APP_URL || "https://chenwei-rag.streamlit.app";
const APP_MARKER = /Self-Evaluating Agentic RAG/;
const WAKE_BUTTON = /get this app back up/i;
const DETECT_MS = 45_000;
const BOOT_MS = 180_000;
const HOLD_MS = 20_000;

async function findInFrames(page, pattern) {
  for (const frame of page.frames()) {
    const el = frame.getByText(pattern).first();
    if (await el.isVisible().catch(() => false)) return el;
  }
  return null;
}

async function waitFor(page, patterns, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    for (const [name, pattern] of Object.entries(patterns)) {
      const el = await findInFrames(page, pattern);
      if (el) return { name, el };
    }
    await page.waitForTimeout(1_000);
  }
  return null;
}

async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage();

  console.log(`Visiting ${APP_URL} ...`);
  await page.goto(APP_URL, { waitUntil: "domcontentloaded", timeout: 60_000 });

  const first = await waitFor(page, { app: APP_MARKER, wake: WAKE_BUTTON }, DETECT_MS);
  if (!first) throw new Error("Saw neither the app nor the wake button.");

  if (first.name === "wake") {
    console.log("App is asleep: clicking the wake button...");
    await first.el.click();
    const booted = await waitFor(page, { app: APP_MARKER }, BOOT_MS);
    if (!booted) throw new Error(`App did not boot within ${BOOT_MS / 1000}s.`);
    console.log("App woke up.");
  } else {
    console.log("App is awake.");
  }

  await page.waitForTimeout(HOLD_MS);
  console.log("Done.");
  await browser.close();
}

main().catch((err) => {
  console.error("Keep-alive failed:", err.message);
  process.exit(1);
});

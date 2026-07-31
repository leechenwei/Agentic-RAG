/**
 * Keep-alive visitor for Streamlit Community Cloud.
 *
 * Streamlit counts a "visit" as a real browser session (websocket), not a
 * plain HTTP GET — so we load the page with headless Chromium. If the app
 * has already gone to sleep, Streamlit shows a wake-up page with a button
 * ("Yes, get this app back up!"); we click it and wait for the app to boot.
 */
const { chromium } = require("playwright");

const APP_URL = process.env.APP_URL || "https://chenwei-rag.streamlit.app";
const BOOT_WAIT_MS = 90_000; // sleeping apps can take ~1 min to boot

async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage();

  console.log(`Visiting ${APP_URL} ...`);
  await page.goto(APP_URL, { waitUntil: "domcontentloaded", timeout: 60_000 });

  // Streamlit's sleep page hosts the wake button inside the page (sometimes
  // in an iframe). Match loosely on the known button text.
  const wakePattern = /get this app back up|wake/i;

  let woke = false;
  for (const frame of page.frames()) {
    const btn = frame.getByText(wakePattern).first();
    if (await btn.isVisible().catch(() => false)) {
      console.log("App is asleep — clicking wake button...");
      await btn.click();
      woke = true;
      break;
    }
  }

  if (woke) {
    console.log(`Waiting up to ${BOOT_WAIT_MS / 1000}s for app to boot...`);
    await page.waitForTimeout(BOOT_WAIT_MS);
  } else {
    // App is awake — hold the session briefly so the visit registers.
    console.log("App appears awake — holding session 15s to register visit.");
    await page.waitForTimeout(15_000);
  }

  const title = await page.title().catch(() => "(no title)");
  console.log(`Done. Page title: ${title}`);

  await browser.close();

  // Sanity check: our app sets a real title; the sleep page does not match it.
  if (!/self-evaluating|streamlit/i.test(title)) {
    console.warn("Warning: unexpected page title — app may not be fully up.");
  }
}

main().catch((err) => {
  console.error("Keep-alive failed:", err);
  process.exit(1);
});

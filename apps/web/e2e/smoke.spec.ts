import { expect, test } from "@playwright/test";
import { demoCredentials, openMatch, signIn } from "./helpers";

// The coach's main journey on the seeded demo workspace: sign in, open a match, follow a number to its
// video evidence, correct a shot (the original stays visible), give insight feedback, open the report.

// Any browser console error or uncaught exception fails the test it happened in.
let problems: string[] = [];
test.beforeEach(({ page }) => {
  problems = [];
  page.on("console", (message) => { if (message.type() === "error" && !message.text().startsWith("Failed to load resource")) problems.push(message.text()); });
  page.on("pageerror", (error) => problems.push(String(error)));
  page.on("response", (response) => { if (response.status() >= 400 && response.status() !== 401) problems.push(`${response.status()} ${response.url()}`); });
});
test.afterEach(() => { expect(problems, "browser console errors").toEqual([]); });

test("signed-out visitors are sent to sign-in, and a wrong password is refused", async ({ page }) => {
  await page.goto("/dashboard/matches");
  await expect(page).toHaveURL(/\/login\?next=/);
  await page.getByLabel("Email").fill(demoCredentials().email);
  await page.getByLabel("Password").fill("definitely-not-the-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator(".form-error")).toContainText("incorrect");
});

test("library, review workspace, correction and report", async ({ page }) => {
  await signIn(page);
  await expect(page.getByRole("row").filter({ hasText: "Sample clip" })).toContainText("Completed");
  await expect(page.getByRole("row").filter({ hasText: "semi-final" })).toContainText("Partial");
  await page.screenshot({ path: "e2e/.results/01-library.png" });

  await openMatch(page, "Sample clip");
  await expect(page.getByLabel("Evidence behind the numbers on this page")).toContainText("calibration good");
  const video = page.locator(".video-box video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 30_000 }).toBeGreaterThanOrEqual(2);
  await page.screenshot({ path: "e2e/.results/02-overview.png", fullPage: true });

  // FR-09: a chart item seeks the video to its evidence
  await page.locator(".flow .hit.click").nth(5).click();
  await expect(page.getByRole("tab", { name: /Rallies/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".rally-detail .eyebrow")).toContainText("Rally 6");
  const start = await page.locator(".timing-row.sel span").nth(1).innerText();
  const [m, s] = start.split(":").map(Number);
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThanOrEqual(m * 60 + s - 1.5);
  await video.evaluate((v: HTMLVideoElement) => v.pause());
  await page.screenshot({ path: "e2e/.results/03-rallies.png", fullPage: true });

  // FR-12: correct a shot class; the model's label stays visible next to the correction
  const row = page.locator(".rally-detail .seq li[data-prov='model_candidate']").first();
  const select = row.locator(".cls select");
  const before = await select.inputValue();
  const after = before === "lob" ? "drive" : "lob";
  await select.selectOption(after);
  const corrected = page.locator(".rally-detail .seq li.is-corrected").filter({ hasText: `was ${before}` });
  await expect(corrected).toHaveCount(1);
  await expect(corrected.locator(".cls select")).toHaveValue(after);
  await corrected.locator(".cls select").selectOption(before);        // put it back; both changes remain in the correction log

  // frame stepping and speed
  const t0 = await video.evaluate((v: HTMLVideoElement) => v.currentTime);
  await page.getByRole("button", { name: "Forward one frame" }).click();
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(t0);
  await page.getByRole("group", { name: "Playback speed" }).getByRole("button", { name: "0.5×" }).click();
  expect(await video.evaluate((v: HTMLVideoElement) => v.playbackRate)).toBe(0.5);

  for (const [tab, marker] of [["Court", ".zonemap"], ["Shots", ".shotmix"], ["Insights", ".db-insight"]] as const) {
    await page.getByRole("tab", { name: tab }).click();
    await expect(page.locator(marker).first()).toBeVisible();
    await page.screenshot({ path: `e2e/.results/04-${tab.toLowerCase()}.png`, fullPage: true });
  }

  // FR-11: every number has its definition one click away
  await page.getByRole("tab", { name: "Court" }).click();
  await page.locator("summary[aria-label='Definition: Contact zones']").first().click();
  await expect(page.locator(".glossary[open]").first()).toContainText("Formula");
  await page.keyboard.press("Escape");

  // FR-20: feedback on an insight
  await page.getByRole("tab", { name: "Insights" }).click();
  const useful = page.getByRole("button", { name: "Useful", exact: true }).first();
  await useful.click();
  await expect(useful).toHaveAttribute("aria-pressed", "true");
  await useful.click();

  await page.getByRole("tab", { name: "Setup" }).click();
  await expect(page.locator(".calib-quality")).toContainText("GOOD");
  await expect(page.locator(".ident-row")).toHaveCount(4);
  await expect(page.locator(".corrections li").first()).toBeVisible();
  await page.screenshot({ path: "e2e/.results/05-setup.png", fullPage: true });

  await page.getByRole("link", { name: "Export report" }).click();
  await expect(page.locator(".report h1")).toContainText("vs");
  await expect(page.locator(".report")).toContainText("Definitions");
  await expect(page.locator(".r-lineage")).toContainText("metrics-");
  await page.screenshot({ path: "e2e/.results/06-report.png", fullPage: true });
});

test("players, opponents, review queue and workspace pages", async ({ page }) => {
  await signIn(page);
  await page.getByRole("link", { name: "Players" }).click();
  await expect(page.getByRole("heading", { name: "Alex Jensen" })).toBeVisible();
  await expect(page.locator(".person").first()).toContainText("rallies won");
  await page.screenshot({ path: "e2e/.results/07-players.png", fullPage: true });

  await page.getByRole("link", { name: "Opponents" }).click();
  const chen = page.locator(".person").filter({ hasText: "Chen / Park" });
  await expect(chen).toContainText("matches combined");
  await expect(page.locator(".person").filter({ hasText: "Santos / Wells" })).toContainText("insufficient evidence");
  await page.screenshot({ path: "e2e/.results/08-opponents.png", fullPage: true });

  await page.getByRole("link", { name: "Review queue" }).click();
  await expect(page.locator(".lib.queue .lib-row").first()).toBeVisible();
  await page.locator(".lib.queue .lib-row").first().click();
  await expect(page.getByRole("tab", { name: /Rallies/ })).toHaveAttribute("aria-selected", "true");

  await page.getByRole("link", { name: "Workspace" }).click();
  await expect(page.locator(".members li")).toHaveCount(1);
  await expect(page.locator(".lib.audit .lib-row").first()).toBeVisible();
  await page.screenshot({ path: "e2e/.results/09-workspace.png", fullPage: true });
});

test("a new match cannot be created without confirming footage rights", async ({ page }) => {
  await signIn(page);
  await page.getByRole("button", { name: "+ New match" }).click();
  const dialog = page.getByRole("dialog");
  for (const [label, value] of [["Your team", "Test One"], ["Partner", "Test Two"], ["Opponent", "Test Three"], ["Opponent partner", "Test Four"]]) {
    await dialog.getByLabel(label, { exact: true }).fill(value);
  }
  const create = dialog.getByRole("button", { name: "Create match" });
  await expect(create).toBeDisabled();
  await expect(dialog).toContainText("blocked until rights are confirmed");
  await dialog.getByRole("checkbox").check();
  await expect(create).toBeEnabled();
  await page.screenshot({ path: "e2e/.results/10-new-match.png" });
  await dialog.getByRole("button", { name: "Close" }).click();
  await expect(dialog).toBeHidden();
});

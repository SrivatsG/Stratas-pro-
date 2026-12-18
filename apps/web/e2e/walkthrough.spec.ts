import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { demoCredentials } from "./helpers";

// Records a captioned tour of the dashboard on the seeded demo workspace.
//   WALKTHROUGH=1 WALKTHROUGH_CLIP=/path/to/short-clip.mp4 npx playwright test walkthrough
// The raw recording lands in e2e/.results; tools/make_walkthrough.py trims the waits listed in
// walkthrough-cuts.json and writes the final MP4. Captions are drawn by this script, nothing else is added.

const SIZE = { width: 1280, height: 720 };
test.skip(!process.env.WALKTHROUGH, "set WALKTHROUGH=1 to record the tour");
test.use({ viewport: SIZE, video: { mode: "on", size: SIZE } });
test.setTimeout(15 * 60_000);

const OVERLAY = `
(() => {
  const mount = () => {
    if (document.getElementById("wt-caption")) return;
    const style = document.createElement("style");
    style.textContent = \`
      #wt-caption { position: fixed; left: 50%; bottom: 26px; transform: translateX(-50%); z-index: 2147483645; max-width: 860px; width: max-content;
        padding: 13px 20px 13px 18px; border-left: 4px solid #d4ff3a; border-radius: 4px; background: rgba(5,6,7,.93); color: #f6f2e8;
        font: 600 19px/1.4 Archivo, system-ui, sans-serif; box-shadow: 0 12px 40px rgba(0,0,0,.6); pointer-events: none; transition: opacity .25s; }
      #wt-caption:empty { opacity: 0; }
      #wt-cursor { position: fixed; z-index: 2147483646; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%; pointer-events: none;
        border: 2px solid #050607; background: rgba(212,255,58,.85); box-shadow: 0 0 0 2px rgba(246,242,232,.9); left: -40px; top: -40px; transition: transform .12s; }
      #wt-cursor.down { transform: scale(.6); }
      #wt-card { position: fixed; inset: 0; z-index: 2147483647; display: grid; place-content: center; gap: 18px; text-align: center; background: #050607; color: #f6f2e8;
        font-family: Archivo, system-ui, sans-serif; transition: opacity .5s; }
      #wt-card.hide { opacity: 0; pointer-events: none; }
      #wt-card b { font-size: 60px; font-weight: 900; letter-spacing: -.03em; text-transform: uppercase; }
      #wt-card b i { color: #d4ff3a; font-style: normal; }
      #wt-card span { font-size: 22px; color: #a9a391; max-width: 900px; }
    \`;
    document.head.append(style);
    const caption = Object.assign(document.createElement("div"), { id: "wt-caption" });
    caption.textContent = sessionStorage.getItem("wt-caption") || "";
    const cursor = Object.assign(document.createElement("div"), { id: "wt-cursor" });
    document.body.append(caption, cursor);
    addEventListener("mousemove", (e) => { cursor.style.left = e.clientX + "px"; cursor.style.top = e.clientY + "px"; }, true);
    addEventListener("mousedown", () => cursor.classList.add("down"), true);
    addEventListener("mouseup", () => cursor.classList.remove("down"), true);
  };
  if (document.body) mount(); else addEventListener("DOMContentLoaded", mount);
})();
`;

class Tour {
  private started = Date.now();
  private cuts: [number, number][] = [];
  constructor(private page: Page) {}

  hold(ms: number) { return this.page.waitForTimeout(ms); }

  async say(text: string, ms = 0) {
    await this.page.evaluate((t) => {
      sessionStorage.setItem("wt-caption", t);
      const el = document.getElementById("wt-caption");
      if (el) el.textContent = t;
    }, text);
    if (ms) await this.hold(ms);
  }

  async card(title: string, sub: string, ms: number) {
    await this.page.evaluate(([t, s]) => {
      document.getElementById("wt-card")?.remove();
      const card = Object.assign(document.createElement("div"), { id: "wt-card" });
      const b = document.createElement("b");
      const [first, ...rest] = t.split("|");
      b.append(first);
      if (rest.length) { const i = document.createElement("i"); i.textContent = rest.join(""); b.append(i); }
      const span = Object.assign(document.createElement("span"), { textContent: s });
      card.append(b, span);
      document.body.append(card);
    }, [title, sub]);
    await this.hold(ms);
    await this.page.evaluate(() => document.getElementById("wt-card")?.classList.add("hide"));
    await this.hold(600);
    await this.page.evaluate(() => document.getElementById("wt-card")?.remove());
  }

  /** Glide the pointer to an element, then click it. */
  async click(target: Locator, pause = 500) {
    let box = await target.boundingBox();
    if (!box || box.y < 0 || box.y + box.height > 720) { await target.scrollIntoViewIfNeeded(); box = await target.boundingBox(); }
    if (box) await this.page.mouse.move(box.x + box.width / 2, box.y + Math.min(box.height / 2, 18), { steps: 22 });
    await this.hold(250);
    await target.click();
    await this.hold(pause);
  }

  async hover(target: Locator, ms = 700) {
    let box = await target.boundingBox();
    if (!box || box.y + Math.min(box.height, 200) / 2 < 0 || box.y + Math.min(box.height, 200) / 2 > 700) { await target.scrollIntoViewIfNeeded(); box = await target.boundingBox(); }
    if (box) await this.page.mouse.move(box.x + box.width / 2, box.y + Math.min(box.height, 200) / 2, { steps: 22 });
    await this.hold(ms);
  }

  async scrollTo(y: number, ms = 900) {
    await this.page.evaluate((top) => window.scrollTo({ top, behavior: "smooth" }), y);
    await this.hold(ms);
  }

  /** Scroll so the element sits `offset` pixels below the top of the window. */
  async focus(target: Locator, offset = 14, ms = 900) {
    const top = await target.first().evaluate((el) => el.getBoundingClientRect().top + window.scrollY);
    await this.scrollTo(Math.max(0, top - offset), ms);
  }

  /** Mark a stretch of waiting to be removed from the final video. */
  async skipping<T>(fn: () => Promise<T>): Promise<T> {
    const from = Date.now() - this.started;
    const out = await fn();
    this.cuts.push([from + 1500, Date.now() - this.started - 500]);
    return out;
  }

  save(dir: string) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(resolve(dir, "walkthrough-cuts.json"), JSON.stringify({ cuts_ms: this.cuts.filter(([a, b]) => b - a > 1000) }, null, 2));
  }
}

test("record the dashboard walkthrough", async ({ page, context }) => {
  await context.addInitScript(OVERLAY);
  const tour = new Tour(page);
  const { email, password } = demoCredentials();
  const clip = process.env.WALKTHROUGH_CLIP;
  page.on("dialog", (dialog) => void dialog.accept(dialog.type() === "prompt" ? "DELETE" : undefined));

  // ---- title and sign-in ----
  await page.goto("/login");
  await tour.card("pickleball|IQ", "A tour of the coach review workspace. Everything shown is sample data from the built-in simulator, not a real match.", 4200);
  await tour.say("Sign in to your workspace. Matches, video and notes are private to the workspace's members.");
  await tour.click(page.getByLabel("Email"), 200);
  await page.getByLabel("Email").pressSequentially(email, { delay: 45 });
  await tour.click(page.getByLabel("Password"), 200);
  await page.getByLabel("Password").pressSequentially(password, { delay: 35 });
  await tour.click(page.getByRole("button", { name: "Sign in" }), 400);
  await expect(page.getByRole("heading", { name: "Matches" })).toBeVisible();

  // ---- library ----
  await tour.say("The match library. Every match shows its processing state: queued, processing, completed, partial or failed.", 1200);
  await tour.hover(page.getByRole("row").filter({ hasText: "semi-final" }).locator(".chip"), 1800);
  await tour.say("The counts at the top add up what is ready to review and how many items still need a person to check them.");
  await tour.hover(page.locator(".kpis > div").nth(2), 2600);

  // ---- new match, rights gate, upload, processing ----
  await tour.say("Adding a match: enter the players, pick the video, and confirm you have the right to upload it.");
  await tour.click(page.getByRole("button", { name: "+ New match" }), 700);
  const dialog = page.getByRole("dialog");
  await dialog.getByLabel("Event").pressSequentially("Club night · court 2", { delay: 28 });
  for (const [label, value] of [["Your team", "Alex Jensen"], ["Partner", "Maya Rivera"], ["Opponent", "Sam Okafor"], ["Opponent partner", "Riya Menon"]]) {
    await dialog.getByLabel(label, { exact: true }).pressSequentially(value, { delay: 24 });
  }
  if (clip) await dialog.locator("input[type=file]").setInputFiles(clip);
  await tour.say("Until the rights box is ticked, the upload stays blocked.");
  await tour.hover(dialog.getByRole("button", { name: /Start processing|Create match/ }), 2200);
  await tour.click(dialog.getByRole("checkbox"), 900);
  await tour.say(clip ? "The video goes straight to storage. Processing then runs in the background." : "The match is created. Its video can be added later.");
  await tour.click(dialog.getByRole("button", { name: /Start processing|Create match/ }), 300);
  await expect(page).toHaveURL(/\/dashboard\/matches\/[0-9a-f-]{36}$/, { timeout: 120_000 });
  const uploaded = page.url();
  if (clip) {
    await tour.say("The status updates by itself while the job runs: file check, footage quality, then player tracking.", 3500);
    await tour.skipping(() => expect(page.locator(".notice")).toContainText(/Partly processed|Processing failed/, { timeout: 8 * 60_000 }));
    await tour.say("Finished as “partial”. The notice says plainly what was done automatically and what still needs a person.", 4200);
    await tour.click(page.getByRole("tab", { name: "Setup" }), 600);
    await tour.focus(page.locator(".stages"), 110);
    await tour.say("The processing record lists each stage with its result, warnings and the model version that ran. Stages with no trained model are skipped, not faked.");
    await tour.hover(page.locator(".stages"), 5200);
  }

  // ---- open the sample match ----
  await tour.say("Now a fully reviewed match. Sample matches are labelled as sample data on every screen.");
  await tour.click(page.getByRole("link", { name: "Matches", exact: true }).first(), 900);
  await tour.click(page.getByRole("row").filter({ hasText: "Sample clip" }), 1200);
  await expect(page.getByRole("tab", { name: "Overview" })).toBeVisible();
  const video = page.locator(".video-box video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 30_000 }).toBeGreaterThanOrEqual(2);
  await tour.say("The scoreboard, then one line of evidence: how many rallies and shots, how many a person has verified, and the calibration quality.");
  await tour.hover(page.locator(".evidence"), 4200);

  // ---- video review ----
  await tour.focus(page.locator(".video-panel"));
  await tour.say("Video review. Tracked players are boxed and named: solid lime for your team, dashed ivory for opponents.");
  await tour.click(page.locator(".scrub .seg").nth(4), 300);
  await tour.click(page.getByRole("button", { name: "Play", exact: true }), 4200);
  await tour.say("Overlays switch on and off independently. Here the calibrated court lines are added.");
  await tour.click(page.getByRole("group", { name: "Overlays" }).getByRole("button", { name: "court" }), 2600);
  await tour.say("Slow motion and single-frame stepping, for checking the exact moment of a shot.");
  await tour.click(page.getByRole("group", { name: "Playback speed" }).getByRole("button", { name: "0.25×" }), 2200);
  await tour.click(page.getByRole("button", { name: "Pause", exact: true }), 300);
  for (let i = 0; i < 4; i++) await tour.click(page.getByRole("button", { name: "Forward one frame" }), 350);
  await tour.click(page.getByRole("group", { name: "Playback speed" }).getByRole("button", { name: "1×", exact: true }), 300);
  await tour.say("The timeline shows every rally: won, lost, or flagged for review. Clicking one jumps the video there.");
  await tour.hover(page.locator(".scrub"), 600);
  await tour.click(page.locator(".scrub .seg").nth(11), 2000);

  // ---- stats with definitions ----
  await tour.say("Match stats compare both teams. Each number carries its sample size, and too-small samples are greyed out.");
  await tour.hover(page.locator(".h2h-row").nth(3), 2600);
  await tour.say("Every metric has its definition, formula and caveats one click away.");
  await tour.click(page.locator(".h2h-row").nth(3).locator("summary"), 4800);
  await page.locator(".h2h-row").nth(3).locator("summary").click();

  // ---- chart to video ----
  await tour.focus(page.locator(".flow"), 90);
  await tour.say("Momentum across the match. Any point on the chart opens that rally in the video.");
  await tour.hover(page.locator(".flow svg"), 2400);
  await tour.click(page.locator(".flow .hit.click").nth(14), 1400);
  await tour.focus(page.locator(".video-panel"), 14, 1400);

  // ---- rally explorer and corrections ----
  await tour.say("The rally opens with its shots in order: time, hitter, shot type and the model's confidence.");
  await tour.hover(page.locator(".rally-detail .seq"), 3800);
  await video.evaluate((v: HTMLVideoElement) => v.pause());
  const row = page.locator(".rally-detail .seq li[data-prov='model_candidate']").nth(1);
  const before = await row.locator(".cls select").inputValue();
  const after = before === "volley" ? "drive" : "volley";
  await tour.say("If the model got a shot wrong, change it. The correction is saved with who made it and when.");
  await tour.hover(row.locator(".cls select"), 900);
  await row.locator(".cls select").selectOption(after);
  await tour.hold(1200);
  await tour.say(`The model's original label, “${before}”, stays on record next to the correction. Nothing is overwritten.`);
  await tour.hover(page.locator(".rally-detail .seq li.is-corrected .was").first(), 4200);
  await tour.say("Shots can also be confirmed, marked “cannot determine from this angle”, or removed. The rally's winner and boundaries are editable too.");
  await tour.hover(page.locator(".rally-detail .seq li[data-prov='model_candidate'] .row-actions").first(), 2400);
  await tour.hover(page.locator(".rally-edit"), 2600);
  await tour.click(page.locator(".rally-actions").getByRole("button", { name: /Bookmark/ }), 900);
  await tour.focus(page.locator(".timing-head"), 130);
  await tour.say("The rally explorer lists every rally. Filters narrow it to wins, losses, bookmarks, or items that need review.");
  await tour.hover(page.locator(".timing-head"), 1800);
  await tour.click(page.getByRole("group", { name: "Filter rallies" }).getByRole("button", { name: "Needs review" }), 3200);
  await tour.click(page.getByRole("group", { name: "Filter rallies" }).getByRole("button", { name: "All" }), 500);

  // ---- court ----
  await tour.scrollTo(0, 600);
  await tour.click(page.getByRole("tab", { name: "Court" }), 700);
  await tour.focus(page.locator(".zone-pair"), 120);
  await tour.say("Court: where each team made contact, split by rallies won and lost. Wording stays observational, never “this caused that”.");
  await tour.hover(page.locator(".zone-pair"), 5200);
  await tour.focus(page.locator(".heat-grid"), 90);
  await tour.say("Occupancy maps show where each player spent their time during rallies, drawn from the calibrated tracks.");
  await tour.hover(page.locator(".heat-grid"), 4600);

  // ---- shots ----
  await tour.scrollTo(0, 600);
  await tour.click(page.getByRole("tab", { name: "Shots" }), 700);
  await tour.focus(page.locator(".shotmix"), 120);
  await tour.say("Shot mix per team. “Unknown” is shown as its own class: shots the footage could not settle are never hidden.");
  await tour.hover(page.locator(".shotmix"), 4800);

  // ---- insights ----
  await tour.scrollTo(0, 600);
  await tour.click(page.getByRole("tab", { name: "Insights" }), 700);
  await tour.focus(page.locator(".db-insight"), 20);
  await tour.say("Insights are written by fixed rules from counted events. Each card gives the claim with its counts, the metric, confidence and caveats.");
  await tour.hover(page.locator(".db-insight").first(), 6200);
  await tour.say("Coaches can add a note, rate an insight, or reject it. Ratings are kept apart from the match data.");
  await tour.click(page.getByRole("button", { name: "Useful", exact: true }).first(), 1500);
  await tour.say("The evidence rallies are one click away.");
  await tour.click(page.locator(".db-insight .clip").nth(1), 1400);
  await tour.focus(page.locator(".video-panel"), 14, 2600);
  await video.evaluate((v: HTMLVideoElement) => v.pause());

  // ---- setup ----
  await tour.click(page.getByRole("tab", { name: "Setup" }), 800);
  await tour.focus(page.locator(".calib"), 90);
  await tour.say("Setup. Court calibration: mark the court's landmarks on a frame, and the fit is scored so you know how far to trust positions.");
  await tour.hover(page.locator(".calib-frame"), 3400);
  await tour.hover(page.locator(".calib-quality"), 2600);
  await tour.focus(page.locator(".ident"), 110);
  await tour.say("Each tracked player is given a name here. Beside it, the record of exactly which pipeline and models produced this match.");
  await tour.hover(page.locator(".ident"), 2600);
  await tour.hover(page.locator(".lineage-list"), 2600);
  await tour.focus(page.locator(".history"), 110);
  await tour.say("Match details, exports, and a history of every change, including the correction made a moment ago.");
  await tour.hover(page.locator(".corrections ul li").first(), 4200);

  // ---- report ----
  await tour.say("The report gathers the evidence summary, statistics, findings and definitions, stamped with the versions that produced them.");
  await tour.click(page.getByRole("link", { name: "Printable report" }), 1800);
  await expect(page.locator(".report h1")).toBeVisible();
  await tour.scrollTo(520, 2200);
  await tour.scrollTo(1250, 2200);
  await tour.scrollTo(2300, 2400);
  await tour.say("It prints or saves as a PDF, and the shots and rallies export as CSV.");
  await tour.scrollTo(0, 800);
  await tour.hover(page.getByRole("button", { name: "Print / save as PDF" }), 2400);

  // ---- people ----
  await tour.say("Players: results combined across matches, using only matches with enough reviewed rallies.");
  await tour.click(page.getByRole("link", { name: "Players" }), 1400);
  await tour.hover(page.locator(".person").first(), 3600);
  await tour.say("Opponents: tendencies appear only after two analysed matches, each with its counts and how much it varied.");
  await tour.click(page.getByRole("link", { name: "Opponents" }), 1400);
  await tour.hover(page.locator(".person").filter({ hasText: "Chen / Park" }).locator(".tend-list"), 4200);
  await tour.say("With a single match there is no scouting claim at all: “insufficient evidence”.");
  await tour.hover(page.locator(".person").filter({ hasText: "Santos / Wells" }), 3400);

  // ---- queue and workspace ----
  await tour.say("The review queue collects the model's least certain calls across all matches, lowest confidence first.");
  await tour.click(page.getByRole("link", { name: "Review queue" }), 1400);
  await tour.hover(page.locator(".lib.queue .lib-row").nth(1), 3400);
  await tour.say("Workspace: members and roles, how long footage is kept, and whether it may ever be used for training. Off by default.");
  await tour.click(page.getByRole("link", { name: "Workspace" }), 1400);
  await tour.hover(page.locator(".rights"), 3800);
  await tour.focus(page.locator(".lib.audit"), 110);
  await tour.say("The audit trail records uploads, edits, exports and deletions with who did them and when.");
  await tour.hover(page.locator(".lib.audit"), 4200);

  // ---- deletion ----
  await page.goto(uploaded);
  await expect(page.getByRole("tab", { name: "Setup" })).toBeVisible();
  await tour.say("Finally, deletion. The workspace owner can delete a match: its video and everything derived from it are removed.");
  await tour.click(page.getByRole("tab", { name: "Setup" }), 700);
  await tour.focus(page.getByRole("button", { name: "Delete match and video" }), 420, 1200);
  await tour.hover(page.getByRole("button", { name: "Delete match and video" }), 2200);
  await page.getByRole("button", { name: "Delete match and video" }).click();
  await expect(page).toHaveURL(/\/dashboard\/matches$/);
  await tour.say("Only an audit entry of the deletion remains.", 3200);

  await tour.say("");
  await tour.card("pickleball|IQ", "Sample data throughout. An analysis assistant for coaches, not a referee.", 4000);
  tour.save(resolve(__dirname, ".results"));
});

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Page } from "@playwright/test";

/** Demo sign-in: PB_DEMO_EMAIL / PB_DEMO_PASSWORD, falling back to apps/api/.env.example (never hard-coded here). */
export function demoCredentials(): { email: string; password: string } {
  const example = readFileSync(resolve(__dirname, "../../api/.env.example"), "utf8");
  const read = (key: string) => process.env[key] ?? new RegExp(`^${key}=(.*)$`, "m").exec(example)?.[1]?.trim() ?? "";
  const email = read("PB_DEMO_EMAIL"), password = read("PB_DEMO_PASSWORD");
  if (!email || !password) throw new Error("Set PB_DEMO_EMAIL and PB_DEMO_PASSWORD, or keep them in apps/api/.env.example");
  return { email, password };
}

export async function signIn(page: Page): Promise<void> {
  const { email, password } = demoCredentials();
  await page.goto("/login");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/dashboard\/matches$/);
  await expect(page.getByRole("heading", { name: "Matches" })).toBeVisible();
}

export async function openMatch(page: Page, event: string): Promise<void> {
  await page.getByRole("row").filter({ hasText: event }).first().click();
  await expect(page).toHaveURL(/\/dashboard\/matches\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("tab", { name: "Overview" })).toBeVisible();
}

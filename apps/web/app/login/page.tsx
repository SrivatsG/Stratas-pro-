"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api, forgetLegacyToken, setWorkspaceId, type User, type Workspace } from "@/lib/api";
import "../dashboard/dashboard.css";
import "../dashboard/app.css";

type Auth = { user: User; workspaces: Workspace[] };

export default function Login() {
  const router = useRouter();
  const [mode, setMode] = useState<"in" | "up">("in");
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const next = () => {
    const wanted = new URLSearchParams(window.location.search).get("next");
    return wanted && wanted.startsWith("/dashboard") ? wanted : "/dashboard";
  };

  // Already signed in (the HttpOnly cookie is invisible to scripts, so ask the API).
  useEffect(() => {
    forgetLegacyToken();
    api.get("/auth/me").then(() => router.replace(next()), () => undefined);
  }, [router]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body = mode === "in" ? { email: form.email, password: form.password } : form;
      const auth = await api.post<Auth>(mode === "in" ? "/auth/login" : "/auth/register", body);
      setWorkspaceId(auth.workspaces[0]?.id ?? null);
      router.replace(next());
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };
  const field = (key: keyof typeof form) => ({ value: form[key], onChange: (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [key]: e.target.value }) });

  return (
    <main className="login">
      <Link href="/" className="wordmark" aria-label="pickleballIQ home"><span className="mark" aria-hidden="true" />pickleball<b>IQ</b></Link>
      <form className="panel login-card" onSubmit={submit} noValidate>
        <p className="eyebrow">{mode === "in" ? "Coach workspace" : "New workspace"}</p>
        <h1 className="display">{mode === "in" ? "Sign in" : "Create account"}</h1>
        <div className="fields one">
          {mode === "up" && <label>Your name<input autoComplete="name" required {...field("name")} /></label>}
          <label>Email<input type="email" autoComplete="email" required {...field("email")} /></label>
          <label>Password<input type="password" autoComplete={mode === "in" ? "current-password" : "new-password"} required minLength={10} {...field("password")} />
            {mode === "up" && <small className="hint">At least 10 characters.</small>}
          </label>
        </div>
        {error && <p className="form-error" role="alert">{error}</p>}
        <button className="btn primary" disabled={busy || !form.email || !form.password || (mode === "up" && !form.name)}>
          {busy ? "One moment…" : mode === "in" ? "Sign in" : "Create account"}
        </button>
        <p className="dim small switch">
          {mode === "in" ? "No account yet?" : "Already have an account?"}{" "}
          <button type="button" className="linkish" onClick={() => { setMode(mode === "in" ? "up" : "in"); setError(null); }}>
            {mode === "in" ? "Create one" : "Sign in"}
          </button>
        </p>
      </form>
      <p className="dim small login-note">Only upload footage you have permission to process. Analysis assistant, not a referee.</p>
    </main>
  );
}

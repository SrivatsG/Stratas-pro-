"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { BRAND, Wordmark } from "@/components/Brand";
import { API_URL, api, forgetLegacyToken, setWorkspaceId, type User, type Workspace } from "@/lib/api";
import "../dashboard/dashboard.css";
import "../dashboard/app.css";

type Auth = { user: User; workspaces: Workspace[] };

// Why Google sign-in came back without signing in (?google=..., set by apps/api/pbapi/routers/auth.py).
const GOOGLE_MESSAGES: Record<string, string> = {
  password: "You already have an account with this email. Sign in with your password once, and Google will work from then on.",
  cancelled: "Google sign-in was cancelled.",
  expired: "That Google sign-in took too long. Try again.",
  closed: "Sign-up is closed. Ask a workspace owner to add you.",
  busy: "Too many attempts from this network. Try again in a few minutes.",
  other: "This email is connected to a different Google account. Sign in with your password.",
  inactive: "This account is not active.",
  off: "Google sign-in is not set up here. Use your email and password.",
  failed: "Google sign-in did not work. Try again, or use your email and password.",
};

/** Google's own mark, in its fixed colours (their branding rules do not allow recolouring it). */
function GoogleMark() {
  return (
    <svg viewBox="0 0 48 48" width="20" height="20" aria-hidden="true">
      <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
      <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
      <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
      <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
    </svg>
  );
}

export default function Login() {
  const router = useRouter();
  const [mode, setMode] = useState<"in" | "up">("in");
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [google, setGoogle] = useState<boolean | null>(null);   // null until the API says whether it is set up
  const next = () => {
    const wanted = new URLSearchParams(window.location.search).get("next");
    return wanted && wanted.startsWith("/dashboard") ? wanted : "/dashboard";
  };

  // Already signed in (the HttpOnly cookie is invisible to scripts, so ask the API).
  useEffect(() => {
    forgetLegacyToken();
    const url = new URL(window.location.href), reason = url.searchParams.get("google");
    if (reason) {
      setError(GOOGLE_MESSAGES[reason] ?? GOOGLE_MESSAGES.failed);
      url.searchParams.delete("google");      // a reload should not repeat the message
      window.history.replaceState(null, "", url);
    }
    api.get<{ google: boolean }>("/auth/options").then((o) => setGoogle(o.google), () => setGoogle(false));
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
  const withGoogle = () => {
    setBusy(true);
    setWorkspaceId(null);
    window.location.assign(`${API_URL}/api/v1/auth/google/start?next=${encodeURIComponent(next())}`);
  };
  // Without its keys the button is hidden from visitors; in development it stays, with a note on what is missing.
  const showGoogle = google !== false || process.env.NODE_ENV !== "production";
  const field = (key: keyof typeof form) => ({ value: form[key], onChange: (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [key]: e.target.value }) });

  return (
    <main className="login">
      <Link href="/" className="wordmark" aria-label={`${BRAND.full} home`}><Wordmark /></Link>
      <form className="panel login-card" onSubmit={submit} noValidate>
        <p className="eyebrow">{mode === "in" ? "Coach workspace" : "New workspace"}</p>
        <h1 className="display">{mode === "in" ? "Sign in" : "Create account"}</h1>
        {showGoogle && (
          <div className="google">
            <button type="button" className="google-btn" onClick={withGoogle} disabled={busy || !google}><GoogleMark />Continue with Google</button>
            <p className="dim small">{google === false ? "Not set up yet: see docs/runbooks/google-sign-in.md" : "New here? This creates your account."}</p>
            <p className="or" aria-hidden="true">or</p>
          </div>
        )}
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
      <p className="dim small login-note">Only upload footage you have permission to process.</p>
    </main>
  );
}

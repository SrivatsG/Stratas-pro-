"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { api, forgetLegacyToken, getWorkspaceId, setWorkspaceId, type User, type Workspace } from "@/lib/api";

type SessionValue = {
  user: User; workspace: Workspace; workspaces: Workspace[]; canEdit: boolean; isOwner: boolean;
  switchWorkspace: (id: string) => void; signOut: () => void; refresh: () => Promise<void>;
};
const SessionContext = createContext<SessionValue | null>(null);

export function useSession(): SessionValue {
  const value = useContext(SessionContext);
  if (!value) throw new Error("useSession must be used inside the dashboard");
  return value;
}

/** Loads the signed-in user, or sends the visitor to /login. Children render only once a session exists. */
export default function SessionGate({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const path = usePathname();
  const [state, setState] = useState<{ user: User; workspaces: Workspace[] } | null>(null);
  const [workspaceId, setWs] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const toLogin = useCallback(() => router.replace(`/login?next=${encodeURIComponent(path)}`), [router, path]);

  const load = useCallback(async () => {
    forgetLegacyToken();
    try {
      const me = await api.get<{ user: User; workspaces: Workspace[] }>("/auth/me");
      setState(me);
      const saved = getWorkspaceId();
      setWs(me.workspaces.find((w) => w.id === saved)?.id ?? me.workspaces[0]?.id ?? null);
      setError(null);
    } catch (e) {
      if ((e as { status?: number }).status === 401) toLogin();
      else setError((e as Error).message);
    }
  }, [toLogin]);

  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    window.addEventListener("pbiq:signed-out", toLogin);
    return () => window.removeEventListener("pbiq:signed-out", toLogin);
  }, [toLogin]);

  const value = useMemo<SessionValue | null>(() => {
    const workspace = state?.workspaces.find((w) => w.id === workspaceId);
    if (!state || !workspace) return null;
    return {
      user: state.user, workspace, workspaces: state.workspaces,
      canEdit: workspace.role !== "viewer", isOwner: workspace.role === "owner",
      switchWorkspace: (id) => { setWorkspaceId(id); setWs(id); router.push("/dashboard/matches"); },
      signOut: () => { void api.post("/auth/logout").catch(() => undefined).finally(() => router.replace("/login")); },
      refresh: load,
    };
  }, [state, workspaceId, router, load]);

  if (error) return <div className="db-wait" role="alert"><p>{error}</p><button className="btn small" onClick={() => void load()}>Try again</button></div>;
  if (!value) return <div className="db-wait" aria-busy="true"><p className="mono dim">Loading workspace…</p></div>;
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

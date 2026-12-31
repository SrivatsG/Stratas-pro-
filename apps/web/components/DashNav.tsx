"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BRAND, Wordmark } from "@/components/Brand";
import { useSession } from "@/components/Session";

const items = [
  { href: "/dashboard/matches", label: "Matches", glyph: "▤" },
  { href: "/dashboard/review", label: "Review queue", glyph: "◉" },
  { href: "/dashboard/players", label: "Players", glyph: "◐" },
  { href: "/dashboard/opponents", label: "Opponents", glyph: "◎" },
  { href: "/dashboard/settings", label: "Workspace", glyph: "⚙" },
];

const initials = (name: string) => name.split(/\s+/).filter(Boolean).map((w) => w[0]).slice(0, 2).join("").toUpperCase();

export default function DashNav() {
  const path = usePathname();
  const { user, workspace, workspaces, switchWorkspace, signOut } = useSession();
  return (
    <aside className="db-side">
      <Link href="/" className="wordmark db-brand" aria-label={`${BRAND.full} home`}><Wordmark /></Link>
      <nav aria-label="Dashboard">
        {items.map((it) => {
          const active = path.startsWith(it.href);
          return (
            <Link key={it.href} href={it.href} className={active ? "db-nav active" : "db-nav"} aria-current={active ? "page" : undefined}>
              <span className="glyph" aria-hidden="true">{it.glyph}</span>{it.label}
            </Link>
          );
        })}
      </nav>
      <div className="db-workspace">
        <span className="avatar">{initials(user.name)}</span>
        <span className="who">
          <b>{user.name}</b>
          {workspaces.length > 1 ? (
            <select aria-label="Workspace" value={workspace.id} onChange={(e) => switchWorkspace(e.target.value)}>
              {workspaces.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
            </select>
          ) : <small>{workspace.name} · {workspace.role}</small>}
        </span>
        <button className="signout" onClick={signOut} title="Sign out">Exit</button>
      </div>
    </aside>
  );
}

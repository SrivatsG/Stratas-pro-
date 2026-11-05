"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const items = [
  { href: "/dashboard", label: "Match review", glyph: "◉" },
  { href: "/dashboard/matches", label: "Matches", glyph: "▤" },
  { href: "/dashboard/players", label: "Players", glyph: "◐" },
  { href: "/dashboard/opponents", label: "Opponents", glyph: "◎" },
];

export default function DashNav() {
  const path = usePathname();
  return (
    <aside className="db-side">
      <Link href="/" className="wordmark db-brand" aria-label="pickleballIQ home"><span className="mark" aria-hidden="true" />pickleball<b>IQ</b></Link>
      <nav aria-label="Dashboard">
        {items.map((it) => {
          const active = it.href === "/dashboard" ? path === "/dashboard" : path.startsWith(it.href);
          return (
            <Link key={it.href} href={it.href} className={active ? "db-nav active" : "db-nav"} aria-current={active ? "page" : undefined}>
              <span className="glyph" aria-hidden="true">{it.glyph}</span>{it.label}
            </Link>
          );
        })}
      </nav>
      <div className="db-workspace">
        <span className="avatar">CJ</span>
        <span><b>Coach Jensen</b><small>Performance workspace</small></span>
      </div>
    </aside>
  );
}

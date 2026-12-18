import type { Metadata } from "next";
import DashNav from "@/components/DashNav";
import SessionGate from "@/components/Session";

import "./dashboard.css";
import "./app.css";

export const metadata: Metadata = { title: "Dashboard · pickleballIQ" };

export default function DashboardLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <SessionGate>
      <div className="db">
        <DashNav />
        <div className="db-main">{children}</div>
      </div>
    </SessionGate>
  );
}

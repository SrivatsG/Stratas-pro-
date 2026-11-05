import type { Metadata } from "next";
import DashNav from "@/components/DashNav";

import "./dashboard.css";

export const metadata: Metadata = { title: "Dashboard · pickleballIQ" };

export default function DashboardLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <div className="db">
      <DashNav />
      <div className="db-main">{children}</div>
    </div>
  );
}

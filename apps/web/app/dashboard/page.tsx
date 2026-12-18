"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

// The dashboard opens on the match library.
export default function DashboardHome() {
  const router = useRouter();
  useEffect(() => { router.replace("/dashboard/matches"); }, [router]);
  return null;
}

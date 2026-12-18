"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";

/** Fetch a GET endpoint. `path` null = wait. `pollMs` re-fetches quietly while it is set. */
export function useLoad<T>(path: string | null, pollMs?: number | null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(path !== null);
  const current = useRef(path);
  current.current = path;

  const reload = useCallback(async (quiet = false) => {
    if (path === null) return;
    if (!quiet) setLoading(true);
    try {
      const result = await api.get<T>(path);
      if (current.current === path) { setData(result); setError(null); }
    } catch (e) {
      if (current.current === path && !quiet) setError((e as Error).message);
    } finally {
      if (current.current === path) setLoading(false);
    }
  }, [path]);

  useEffect(() => { setData(null); void reload(); }, [reload]);
  useEffect(() => {
    if (!pollMs || path === null) return;
    const id = window.setInterval(() => void reload(true), pollMs);
    return () => window.clearInterval(id);
  }, [pollMs, path, reload]);

  return { data, error, loading, reload, setData };
}

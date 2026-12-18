"use client";

import { createContext, useContext } from "react";
import { type Glossary as GlossaryData } from "@/lib/api";
import { useLoad } from "@/lib/useLoad";

const GlossaryContext = createContext<GlossaryData | null>(null);

export function GlossaryProvider({ children }: { children: React.ReactNode }) {
  const { data } = useLoad<GlossaryData>("/metrics/glossary");
  return <GlossaryContext.Provider value={data}>{children}</GlossaryContext.Provider>;
}

export const useGlossary = () => useContext(GlossaryContext);

/** The "i" next to a number: what the metric means, how it is computed, what it needs and where it can mislead. */
export default function Info({ id }: { id: string }) {
  const metric = useGlossary()?.metrics.find((m) => m.id === id);
  if (!metric) return null;
  return (
    <details className="glossary">
      <summary aria-label={`Definition: ${metric.name}`}>i</summary>
      <div>
        <b>{metric.name}</b>
        <p>{metric.definition}</p>
        <p className="g-row"><span>Formula</span>{metric.formula}</p>
        <p className="g-row"><span>Needs</span>{metric.requires.join(", ")}</p>
        <p className="g-row"><span>Caveat</span>{metric.caveats}</p>
        <p className="g-row"><span>Minimum</span>{metric.min_sample} samples, otherwise shown as insufficient evidence</p>
      </div>
    </details>
  );
}

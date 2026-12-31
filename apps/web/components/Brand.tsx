// The product name lives here and in app/layout.tsx (page titles). Change it in both places to rename the app.
export const BRAND = { company: "Stratas", suffix: "Pro", full: "Stratas Pro", owner: "Stratas Sports Management" };

/** The bolt from the Stratas logo, traced, in a 262 x 380 box. */
export const BOLT: [number, number][] = [[262, 0], [68, 69], [0, 136], [76, 124], [0, 380], [188, 122], [124, 127]];
export const BOLT_SIZE = { w: 262, h: 380 };

export function Bolt({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 262 380" aria-hidden="true">
      <polygon points={BOLT.map((p) => p.join(",")).join(" ")} fill="currentColor" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <>
      <Bolt className="wm-bolt" />
      <span className="wm-text">{BRAND.company}<b>{BRAND.suffix}</b></span>
    </>
  );
}

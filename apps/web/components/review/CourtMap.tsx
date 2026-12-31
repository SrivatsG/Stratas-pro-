// Top-down court in the shared court frame: metres, x across (-3.05..3.05), y from the near baseline (0) to the far one (13.41).
// The near baseline is drawn at the bottom. Used for the live position view and for occupancy heat-maps.

import { TEAM_RGB } from "@/components/charts";

export const COURT = { half: 3.048, length: 13.4112, net: 6.7056, kitchen: 2.1336 };
const X0 = -4.5, X1 = 4.5, Y0 = -3.0, Y1 = COURT.length + 3.0;
const S = 30; // px per metre
const W = (X1 - X0) * S, H = (Y1 - Y0) * S;
const px = (x: number) => (x - X0) * S;
const py = (y: number) => (Y1 - y) * S;

export type Dot = { id: string; label: string; team: "us" | "them" | null; x: number; y: number };
export type Heat = { grid: number[][]; cols: number; rows: number; cell_m: number };

export default function CourtMap({ dots = [], trails = {}, heat, heatTeam = "us", caption, label }: {
  dots?: Dot[]; trails?: Record<string, [number, number][]>; heat?: Heat | null; heatTeam?: "us" | "them"; caption?: string; label: string;
}) {
  const max = heat ? Math.max(...heat.grid.flat(), 1e-9) : 0;
  const near = COURT.net - COURT.kitchen, far = COURT.net + COURT.kitchen;
  return (
    <figure className="courtmap">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        <rect x="0" y="0" width={W} height={H} rx="10" className="cm-surround" />
        {heat && heat.grid.map((row, r) => row.map((v, c) => v > 0 && (
          <rect key={`${r}-${c}`} x={px(X0 + c * heat.cell_m)} y={py(Y0 + (r + 1) * heat.cell_m)} width={heat.cell_m * S} height={heat.cell_m * S}
            fill={`rgba(${TEAM_RGB[heatTeam]},${(0.06 + 0.86 * Math.pow(v / max, 0.6)).toFixed(3)})`}>
            <title>{`${(v * 100).toFixed(1)}% of tracked rally time`}</title>
          </rect>
        )))}
        <rect x={px(-COURT.half)} y={py(far)} width={COURT.half * 2 * S} height={COURT.kitchen * 2 * S} className="cm-kitchen" />
        <rect x={px(-COURT.half)} y={py(COURT.length)} width={COURT.half * 2 * S} height={COURT.length * S} className="cm-lines" />
        <line x1={px(-COURT.half)} x2={px(COURT.half)} y1={py(near)} y2={py(near)} className="cm-line" />
        <line x1={px(-COURT.half)} x2={px(COURT.half)} y1={py(far)} y2={py(far)} className="cm-line" />
        <line x1={px(0)} x2={px(0)} y1={py(0)} y2={py(near)} className="cm-line" />
        <line x1={px(0)} x2={px(0)} y1={py(far)} y2={py(COURT.length)} className="cm-line" />
        <line x1={px(-COURT.half - 0.3)} x2={px(COURT.half + 0.3)} y1={py(COURT.net)} y2={py(COURT.net)} className="cm-net" />
        <text x={px(COURT.half) + 8} y={py(COURT.net) + 4} className="cm-tick">NET</text>
        <text x={px(0)} y={H - 8} textAnchor="middle" className="cm-tick">near baseline · camera side</text>
        {Object.entries(trails).map(([id, pts]) => pts.length > 1 && (
          <polyline key={id} points={pts.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ")} className="cm-trail" />
        ))}
        {dots.map((d) => (
          <g key={d.id} transform={`translate(${px(d.x).toFixed(1)},${py(d.y).toFixed(1)})`}>
            <circle r="13" className={d.team === "us" ? "cm-dot us" : d.team === "them" ? "cm-dot them" : "cm-dot none"} />
            <text textAnchor="middle" dy="4" className={d.team === "us" ? "cm-dot-label dark" : "cm-dot-label"}>{d.label}</text>
          </g>
        ))}
      </svg>
      {caption && <figcaption><span className="muted">{caption}</span></figcaption>}
    </figure>
  );
}

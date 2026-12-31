// Findings modules, modelled on how sports broadcasters present match data:
// ATP-style mirrored head-to-head bars, Wimbledon-style momentum flow, NBA-style
// zone charts and Hawk-Eye-style placement summaries. Pure SVG/HTML, no chart lib.
//
// Encoding rule: our team = solid lime, opponents = cyan with a hatch/outline
// (secondary cue — so the pair also reads without colour). Every series is
// also direct-labelled, so identity never relies on colour alone.

import { SHOT_CLASSES, type ShotClass } from "@/lib/api";

/** Fill colour of a heat map, as "r,g,b": it follows the team being shown. */
export const TEAM_RGB = { us: "185,242,20", them: "20,220,210" };

const Defs = () => (
  <defs>
    <pattern id="hatch-ivory" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="rgba(20,220,210,0.10)" />
      <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(20,220,210,0.75)" strokeWidth="1.5" />
    </pattern>
  </defs>
);

export type H2HRow = { label: string; us: number | null; them: number | null; unit: string; better: "high" | "low" | "none"; n: string; insufficient?: boolean; info?: React.ReactNode };

export function HeadToHead({ rows, us, them }: { rows: readonly H2HRow[]; us: string; them: string }) {
  return (
    <div className="h2h">
      <div className="h2h-legend">
        <span><i className="sw lime" /> {us}</span>
        <span>{them} <i className="sw hatch" /></span>
      </div>
      {rows.map((r) => {
        // A value without enough samples is shown greyed with its count, never as a confident number.
        const known = r.us !== null && r.them !== null && !r.insufficient;
        const max = Math.max(r.us ?? 0, r.them ?? 0) || 1;
        const usLead = !known || r.better === "none" ? null : r.better === "high" ? r.us! > r.them! : r.us! < r.them!;
        const fmt = (v: number | null) => (v === null ? "—" : `${v}${r.unit}`);
        return (
          <div className={`h2h-row ${known ? "" : "weak"}`} key={r.label} title={`${r.label}: ${fmt(r.us)} vs ${fmt(r.them)} · ${r.n}`}>
            <div className="h2h-values">
              <b className={usLead === true ? "lead" : ""}>{fmt(r.us)}</b>
              <span>{r.label}{r.info}</span>
              <b className={usLead === false ? "lead" : ""}>{fmt(r.them)}</b>
            </div>
            <div className="h2h-bars" aria-hidden="true">
              <div className="h2h-half left"><i style={{ width: `${((r.us ?? 0) / max) * 100}%` }} /></div>
              <div className="h2h-half right"><i style={{ width: `${((r.them ?? 0) / max) * 100}%` }} /></div>
            </div>
            <small>{r.insufficient ? `insufficient evidence · ${r.n}` : r.n}</small>
          </div>
        );
      })}
    </div>
  );
}

export function PointFlow({ flow, games }: { flow: { game: number; results: number[] }[]; games: { us: number; them: number }[] }) {
  const all = flow.flatMap((g) => g.results.map((r) => ({ r, game: g.game })));
  let m = 0;
  const margins = all.map((p) => (m += p.r ? 1 : -1));
  const W = 900, H = 240, pad = { l: 34, r: 12, t: 28, b: 26 };
  const hi = Math.max(3, ...margins) + 1, lo = Math.min(-3, ...margins) - 1;
  const x = (i: number) => pad.l + (i / (all.length - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + ((hi - v) / (hi - lo)) * (H - pad.t - pad.b);
  // Broadcast-style summary: final margin, longest winning run, lead changes.
  let run = 0, best = 0, changes = 0;
  all.forEach((p, i) => { run = p.r ? run + 1 : 0; best = Math.max(best, run); if (i && Math.sign(margins[i]) !== Math.sign(margins[i - 1]) && margins[i] !== 0) changes++; });
  const final = margins[margins.length - 1];
  const pts = margins.map((v, i) => [x(i), y(v)] as const);
  const path = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
  const area = `${path}L${x(all.length - 1)},${y(0)}L${x(0)},${y(0)}Z`;
  let idx = 0;
  const bounds = flow.map((g) => { const s = idx; idx += g.results.length; return { s, e: idx - 1, game: g.game }; });
  const step = Math.max(2, Math.ceil((hi - lo) / 5 / 2) * 2);
  const ticks = Array.from({ length: Math.floor(hi / step) - Math.ceil(lo / step) + 1 }, (_, i) => (Math.ceil(lo / step) + i) * step);
  return (
    <figure className="flow">
      <div className="flow-stats">
        <div><b className="display">{final > 0 ? "+" : ""}{final}</b><span>final margin</span></div>
        <div><b className="display">{best}</b><span>longest run</span></div>
        <div><b className="display">{changes}</b><span>lead changes</span></div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Rally margin across ${all.length} rallies; final margin ${margins[margins.length - 1] > 0 ? "+" : ""}${margins[margins.length - 1]}`}>
        <Defs />
        <clipPath id="flow-above"><rect x="0" y="0" width={W} height={y(0)} /></clipPath>
        <clipPath id="flow-below"><rect x="0" y={y(0)} width={W} height={H} /></clipPath>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis-zero" : "grid"} />
            <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" className="tick">{t > 0 ? `+${t}` : t}</text>
          </g>
        ))}
        {bounds.map((b, i) => (
          <g key={b.game}>
            {i > 0 && <line x1={x(b.s - 0.5)} x2={x(b.s - 0.5)} y1={pad.t - 14} y2={H - pad.b} className="game-split" />}
            <text x={(x(b.s) + x(b.e)) / 2} y={pad.t - 12} textAnchor="middle" className="game-label">
              G{b.game} · {games[i].us}–{games[i].them}
            </text>
          </g>
        ))}
        <path d={area} fill="rgba(185,242,20,0.16)" clipPath="url(#flow-above)" />
        <path d={area} fill="url(#hatch-ivory)" clipPath="url(#flow-below)" />
        <path d={path} className="flow-line" pathLength={1} />
        {pts.map((p, i) => (
          <rect key={i} x={p[0] - (W / all.length) / 2} y={pad.t} width={W / all.length} height={H - pad.t - pad.b} className="hit">
            <title>{`Rally ${i + 1} · G${all[i].game} · ${all[i].r ? "won" : "lost"} · margin ${margins[i] > 0 ? "+" : ""}${margins[i]}`}</title>
          </rect>
        ))}
        <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r="4.5" className="flow-end" />
        <text x={W - pad.r} y={H - 6} textAnchor="end" className="tick">Rally {all.length}</text>
        <text x={pad.l} y={H - 6} className="tick">Rally 1</text>
      </svg>
      <figcaption>
        <span><i className="sw lime" /> ahead</span>
        <span><i className="sw hatch" /> behind</span>
        <span className="muted">Cumulative rallies won minus lost · side-out rallies included</span>
      </figcaption>
    </figure>
  );
}

type ZoneShares = { kitchenL: number; kitchenR: number; transitionL: number; transitionR: number; baselineL: number; baselineR: number };

export function ZoneMap({ shares, n, caption, unit = "rallies", what = "contacts", team = "us" }: { shares: ZoneShares; n: number; caption: string; unit?: string; what?: string; team?: "us" | "them" }) {
  const W = 360, H = 300, x0 = 30, x1 = 330, yK = 40, yT = 120, yB = 205, yE = 280;
  const max = Math.max(...Object.values(shares), 1e-9);
  const zone = (key: keyof ZoneShares, x: number, yTop: number, h: number, name: string) => {
    const v = shares[key];
    return (
      <g key={key}>
        <rect x={x + 1} y={yTop + 1} width={(x1 - x0) / 2 - 2} height={h - 2} rx="3" fill={`rgba(${TEAM_RGB[team]},${(0.04 + Math.pow(v / max, 1.8) * 0.82).toFixed(3)})`}>
          <title>{`${name}: ${v}% of ${what} · n=${n} ${unit}`}</title>
        </rect>
        <text x={x + (x1 - x0) / 4} y={yTop + h / 2 + 2} textAnchor="middle" className={v / max > 0.72 ? "zone-val dark" : "zone-val"}>{v}%</text>
        <text x={x + (x1 - x0) / 4} y={yTop + h / 2 + 18} textAnchor="middle" className={v / max > 0.72 ? "zone-name dark" : "zone-name"}>{name}</text>
      </g>
    );
  };
  const mid = (x0 + x1) / 2;
  return (
    <figure className="zonemap">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Contact share by court zone, ${caption}`}>
        <rect x={x0 - 14} y={yK - 26} width={x1 - x0 + 28} height={yE - yK + 40} rx="10" className="court-surround" />
        <line x1={x0 - 10} x2={x1 + 10} y1={yK - 10} y2={yK - 10} className="net" />
        <text x={mid} y={yK - 16} textAnchor="middle" className="tick">NET</text>
        {zone("kitchenL", x0, yK, yT - yK, "Kitchen L")}
        {zone("kitchenR", mid, yK, yT - yK, "Kitchen R")}
        {zone("transitionL", x0, yT, yB - yT, "Transition L")}
        {zone("transitionR", mid, yT, yB - yT, "Transition R")}
        {zone("baselineL", x0, yB, yE - yB, "Baseline L")}
        {zone("baselineR", mid, yB, yE - yB, "Baseline R")}
        <rect x={x0} y={yK} width={x1 - x0} height={yE - yK} className="court-lines" />
        <line x1={x0} x2={x1} y1={yT} y2={yT} className="court-line strong" />
        <line x1={mid} x2={mid} y1={yT} y2={yE} className="court-line" />
      </svg>
      <figcaption><span className="muted">{caption} · n = {n} {unit}</span></figcaption>
    </figure>
  );
}

export function ShotMix({ data, team = "us" }: { data: { cls: ShotClass; count: number; conf: number | null }[]; team?: "us" | "them" }) {
  const total = data.reduce((a, d) => a + d.count, 0);
  const max = Math.max(...data.map((d) => d.count), 1);
  const ordered = SHOT_CLASSES.map((c) => data.find((d) => d.cls === c)!).filter(Boolean);
  return (
    <div className={`shotmix ${team}`} role="table" aria-label="Shot classes by count with average model confidence">
      {ordered.map((d) => (
        <div className={`shot-row ${d.cls === "unknown" ? "unknown" : ""}`} role="row" key={d.cls} title={`${d.cls}: ${d.count} shots (${((d.count / total) * 100).toFixed(1)}%)${d.cls === "unknown" ? " · not classifiable from this footage" : d.conf ? ` · avg model confidence ${d.conf.toFixed(2)}` : " · all labelled by a person"}`}>
          <span role="cell" className="shot-name">{d.cls}</span>
          <span role="cell" className="shot-bar"><i style={{ width: `${(d.count / max) * 100}%` }} /></span>
          <span role="cell" className="shot-count tnum">{d.count}</span>
          <span role="cell" className="shot-conf tnum">{d.conf ? d.conf.toFixed(2) : "—"}</span>
        </div>
      ))}
      <div className="shot-foot"><span>{total} shot events</span><span>count</span><span>avg conf</span></div>
    </div>
  );
}

export function Radar({ values, labels, highlight, size = 320 }: { values: number[]; labels: string[]; highlight: boolean[]; size?: number }) {
  const c = size / 2, r = size / 2 - 58, n = values.length;
  const pt = (i: number, v: number) => {
    const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
    return [c + Math.cos(a) * r * (v / 10), c + Math.sin(a) * r * (v / 10)] as const;
  };
  const poly = values.map((v, i) => pt(i, v).join(",")).join(" ");
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="radar" role="img" aria-label={labels.map((l, i) => `${l} ${values[i] || "not assessed"}`).join(", ")}>
      {[2.5, 5, 7.5, 10].map((ring) => (
        <polygon key={ring} points={values.map((_, i) => pt(i, ring).join(",")).join(" ")} className="radar-ring" />
      ))}
      {values.map((_, i) => { const [x, y] = pt(i, 10); return <line key={i} x1={c} y1={c} x2={x} y2={y} className="radar-spoke" />; })}
      <polygon points={poly} className="radar-area" />
      {values.map((v, i) => {
        const [x, y] = pt(i, v);
        const [lx, ly] = pt(i, 12.6);
        return (
          <g key={i}>
            {v > 0 && <circle cx={x} cy={y} r="4" className={highlight[i] ? "radar-dot lime" : "radar-dot"}><title>{`${labels[i]}: ${v}/10`}</title></circle>}
            <text x={lx} y={ly} textAnchor={Math.abs(lx - c) < 8 ? "middle" : lx > c ? "start" : "end"} dominantBaseline="middle" className={highlight[i] ? "radar-label lime" : "radar-label"}>
              {labels[i]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function Spark({ values, w = 120, h = 34 }: { values: number[]; w?: number; h?: number }) {
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const d = values.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(1, values.length - 1)) * (w - 6) + 3).toFixed(1)},${(h - 4 - ((v - min) / span) * (h - 8)).toFixed(1)}`).join("");
  return <svg viewBox={`0 0 ${w} ${h}`} width={w} height={h} className="spark" aria-hidden="true"><path d={d} /></svg>;
}

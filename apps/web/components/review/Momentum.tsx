import { type MetricValues } from "@/lib/api";

type Flow = MetricValues["match_flow"];

/** Rally margin through the match. Every rally is a click target that opens it in the video. */
export default function Momentum({ flow, score, onPick }: { flow: Flow; score: { us: number; them: number }[]; onPick: (rallyId: string) => void }) {
  const pts = flow.flow;
  if (pts.length < 2) return <p className="empty">Momentum appears once at least two rallies are recorded.</p>;
  const W = 900, H = 240, pad = { l: 34, r: 12, t: 28, b: 26 };
  const margins = pts.map((p) => p.margin);
  const hi = Math.max(3, ...margins) + 1, lo = Math.min(-3, ...margins) - 1;
  const x = (i: number) => pad.l + (i / (pts.length - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + ((hi - v) / (hi - lo)) * (H - pad.t - pad.b);
  const path = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.margin).toFixed(1)}`).join("");
  const area = `${path}L${x(pts.length - 1)},${y(0)}L${x(0)},${y(0)}Z`;
  const step = Math.max(2, Math.ceil((hi - lo) / 5 / 2) * 2);
  const ticks = Array.from({ length: Math.floor(hi / step) - Math.ceil(lo / step) + 1 }, (_, i) => (Math.ceil(lo / step) + i) * step);
  const games: { game: number; s: number; e: number }[] = [];
  pts.forEach((p, i) => {
    if (p.game === null) return;
    const last = games[games.length - 1];
    if (last && last.game === p.game) last.e = i; else games.push({ game: p.game, s: i, e: i });
  });
  const sign = (v: number) => (v > 0 ? `+${v}` : `${v}`);
  return (
    <figure className="flow">
      <div className="flow-stats">
        <div><b className="display">{sign(flow.final_margin)}</b><span>final margin</span></div>
        <div><b className="display">{flow.longest_run}</b><span>longest run</span></div>
        <div><b className="display">{flow.lead_changes}</b><span>lead changes</span></div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Rally margin across ${pts.length} rallies; final margin ${sign(flow.final_margin)}`}>
        <defs>
          <pattern id="m-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="rgba(246,242,232,0.08)" /><line x1="0" y1="0" x2="0" y2="6" stroke="rgba(246,242,232,0.55)" strokeWidth="1.5" />
          </pattern>
          <clipPath id="m-above"><rect x="0" y="0" width={W} height={y(0)} /></clipPath>
          <clipPath id="m-below"><rect x="0" y={y(0)} width={W} height={H} /></clipPath>
        </defs>
        {ticks.map((t) => (
          <g key={t}><line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis-zero" : "grid"} /><text x={pad.l - 8} y={y(t) + 4} textAnchor="end" className="tick">{t > 0 ? `+${t}` : t}</text></g>
        ))}
        {games.map((g, i) => (
          <g key={g.game}>
            {i > 0 && <line x1={x(g.s - 0.5)} x2={x(g.s - 0.5)} y1={pad.t - 14} y2={H - pad.b} className="game-split" />}
            <text x={(x(g.s) + x(g.e)) / 2} y={pad.t - 12} textAnchor="middle" className="game-label">G{g.game}{score[g.game - 1] ? ` · ${score[g.game - 1].us}–${score[g.game - 1].them}` : ""}</text>
          </g>
        ))}
        <path d={area} fill="rgba(212,255,58,0.16)" clipPath="url(#m-above)" />
        <path d={area} fill="url(#m-hatch)" clipPath="url(#m-below)" />
        <path d={path} className="flow-line" />
        {pts.map((p, i) => (
          <rect key={p.rally_id} x={x(i) - (W / pts.length) / 2} y={pad.t} width={W / pts.length} height={H - pad.t - pad.b} className="hit click" onClick={() => onPick(p.rally_id)}>
            <title>{`Rally ${p.number}${p.game ? ` · G${p.game}` : ""} · ${p.winner === "us" ? "won" : p.winner === "them" ? "lost" : "winner not recorded"} · margin ${sign(p.margin)} · click to open`}</title>
          </rect>
        ))}
        <circle cx={x(pts.length - 1)} cy={y(margins[margins.length - 1])} r="4.5" className="flow-end" />
        <text x={W - pad.r} y={H - 6} textAnchor="end" className="tick">Rally {pts.length}</text>
        <text x={pad.l} y={H - 6} className="tick">Rally 1</text>
      </svg>
      <figcaption>
        <span><i className="sw lime" /> ahead</span><span><i className="sw hatch" /> behind</span>
        <span className="muted">Cumulative rallies won minus lost · click a rally to open it{flow.unknown_winner ? ` · ${flow.unknown_winner} rallies have no recorded winner (flat)` : ""}</span>
      </figcaption>
    </figure>
  );
}

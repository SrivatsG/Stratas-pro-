import { Radar, Spark } from "@/components/charts";
import { AIX_DIMENSIONS, roster } from "@/lib/sample-data";

const short = ["Comp", "Tech", "Tact", "Phys", "Velo", "Resil", "Avail", "Window", "Intl", "Comm"];

export default function Players() {
  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Player development · sample</p><h1 className="display">Players</h1></div>
        <button className="btn primary">+ Add player</button>
      </div>
      <section className="people">
        {roster.map((p) => (
          <article className="panel person" key={p.id}>
            <header>
              <span className="avatar lg">{p.id}</span>
              <span className="chip">{p.tier}</span>
            </header>
            <h2 className="display">{p.name}</h2>
            <div className="person-stats mono">
              <span><b>{p.winRate}%</b> win rate</span>
              <span><b>{p.matches}</b> matches</span>
              <Spark values={p.trend} />
            </div>
            <div className="person-radar">
              <Radar values={p.aix} labels={short} highlight={AIX_DIMENSIONS.map((d) => d.video)} size={300} />
            </div>
            {p.matches < 5 && <p className="insufficient mono">Insufficient evidence for velocity and international potential · {p.matches} matches</p>}
          </article>
        ))}
      </section>
      <p className="dim small legend-line"><i className="sw lime" /> Dimension fed by match video · scores are rules-based, versioned and need human review</p>
    </div>
  );
}

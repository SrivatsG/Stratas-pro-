import Link from "next/link";
import MatchScroll from "@/components/MatchScroll";
import Reveal from "@/components/Reveal";
import { HeadToHead, PointFlow, Radar, ZoneMap } from "@/components/charts";
import { AIX_DIMENSIONS, SHOT_CLASSES, headToHead, match, rallyFlow, roster, zones } from "@/lib/sample-data";
import "./landing.css";

const pathway = ["Identify", "Assess", "Develop", "Measure", "Represent", "Commercialise"];
const shortAix = ["Competitive", "Technical", "Tactical", "Physical", "Velocity", "Resilience", "Availability", "Dev. window", "International", "Commercial"];

function Tape({ tone, reverse }: { tone: "lime" | "ivory"; reverse?: boolean }) {
  const words = SHOT_CLASSES.map((c) => c.toUpperCase());
  return (
    <div className={`tape ${tone}`} aria-hidden="true">
      <div className={`tape-track ${reverse ? "rev" : ""}`}>
        {[0, 1].map((k) => (
          <span key={k}>{words.map((w) => <span key={w} className={w === "UNKNOWN" ? "o" : ""}>{w}<i>✦</i></span>)}</span>
        ))}
      </div>
    </div>
  );
}

export default function Landing() {
  const athlete = roster[2];
  return (
    <main className="lp">
      <Reveal />
      <header className="lp-nav">
        <Link href="/" className="wordmark" aria-label="pickleballIQ home"><span className="mark" aria-hidden="true" />pickleball<b>IQ</b></Link>
        <nav aria-label="Sections">
          <a href="#top">Rally</a>
          <a href="#match">Match</a>
          <a href="#athletes">Athletes</a>
        </nav>
        <Link href="/dashboard" className="btn small primary">Dashboard <span className="arrow">→</span></Link>
      </header>

      <div id="top"><MatchScroll /></div>

      <section className="tapes" aria-label="Shot classes, unknown included">
        <Tape tone="lime" />
        <Tape tone="ivory" reverse />
      </section>

      <section className="lp-section match" id="match">
        <header className="ed-head" data-reveal>
          <p className="kicker mono">{match.event} · {match.date} · sample data</p>
          <h2 className="display">Jensen / Rivera<br /><span className="def say">def.</span> Chen / Park</h2>
          <p className="ed-score mono">{match.games.map((g) => `${g.us}–${g.them}`).join("   ")}</p>
        </header>

        <div className="ed-grid">
          <figure className="ed-flow" data-reveal>
            <figcaption className="ed-cap"><span className="mono">Rally margin</span><span className="say">Never trailed. Not once in {match.rallies} rallies.</span></figcaption>
            <PointFlow flow={rallyFlow} games={match.games} />
          </figure>
          <div className="ed-h2h" data-reveal style={{ ["--d" as string]: "120ms" }}>
            <p className="ed-cap"><span className="mono">Match stats</span><span className="say">The kitchen decided it.</span></p>
            <HeadToHead rows={headToHead} us={match.title.us} them={match.title.them} />
          </div>
          <div className="ed-zones" data-reveal>
            <p className="ed-cap"><span className="mono">Where they hit from</span><span className="say">Won rallies lived at the line; lost ones drifted back.</span></p>
            <div className="zone-pair">
              <ZoneMap shares={zones.won} n={zones.n.won} caption="Rallies won" />
              <ZoneMap shares={zones.lost} n={zones.n.lost} caption="Rallies lost" />
            </div>
          </div>
        </div>
      </section>

      <section className="lp-section athletes" id="athletes">
        <header className="ed-head" data-reveal>
          <p className="kicker mono">Athlete Intelligence Index · sample</p>
          <h2 className="display">{athlete.name}</h2>
          <p className="ed-score mono">{athlete.tier} · {athlete.matches} tracked matches</p>
        </header>
        <div className="aix" data-reveal>
          <div className="aix-chart"><Radar values={athlete.aix} labels={shortAix} highlight={AIX_DIMENSIONS.map((d) => d.video)} size={440} /></div>
          <div className="aix-side">
            <p className="say big">Four of ten dimensions are measured straight off match video. The rest come from coaches, tests and results — and every change needs evidence.</p>
            <ul className="aix-legend">
              <li><i className="sw lime" /> Fed by match video</li>
              <li><i className="sw ring" /> Assessed elsewhere</li>
            </ul>
            <ol className="pathway">
              {pathway.map((p, i) => <li key={p} className={i === 3 ? "here" : ""}><span className="mono">{String(i + 1).padStart(2, "0")}</span>{p}</li>)}
            </ol>
          </div>
        </div>
      </section>

      <section className="principles">
        {[
          ["Not a referee.", "No automated fault calls. No promised speed or spin."],
          ["Unknown is an answer.", "Low confidence stays visible instead of becoming a guess."],
          ["Coach in control.", "Correct, reject, annotate. Every change is traceable."],
          ["Rights first.", "Only footage you are authorised to process."],
        ].map(([t, d], i) => (
          <div key={t} data-reveal style={{ ["--d" as string]: `${i * 80}ms` }}>
            <span className="mono">{String(i + 1).padStart(2, "0")}</span>
            <h3 className="display">{t}</h3>
            <p>{d}</p>
          </div>
        ))}
      </section>

      <footer className="lp-footer">
        <div className="footer-cta" data-reveal>
          <Link href="/dashboard" className="btn primary">Open the dashboard <span className="arrow">→</span></Link>
          <Link href="/dashboard/matches" className="btn">Match library</Link>
        </div>
        <p className="giant display" aria-hidden="true">pickleball<span>IQ</span></p>
      </footer>
    </main>
  );
}

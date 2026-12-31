import Link from "next/link";
import { BRAND, Wordmark } from "@/components/Brand";
import StrataScene from "@/components/StrataScene";
import "./landing.css";

// Positions run along the swoosh path below (viewBox 1200 x 420).
const PATHWAY = [
  { name: "Identify", text: "Spot the player", x: 70, y: 332 },
  { name: "Assess", text: "Watch real matches", x: 262, y: 338, pro: true },
  { name: "Develop", text: "Train what the video shows", x: 470, y: 306, pro: true },
  { name: "Measure", text: "Check it changed", x: 690, y: 240, pro: true },
  { name: "Represent", text: "Make the case with evidence", x: 905, y: 150 },
  { name: "Commercialise", text: "Build the career", x: 1056, y: 82 },
];

const PROMISES = [
  ["It won’t play referee", "No automatic fault calls, and no promises about ball speed or spin."],
  ["It won’t guess", "When it isn’t sure, it says “unknown” and asks you to look."],
  ["It won’t overrule you", "Correct anything. Your change and the original are both kept."],
  ["It won’t use borrowed footage", "You confirm you have the right to use a video before it uploads."],
];

export default function Landing() {
  return (
    <div className="lp">
      <header className="lp-nav">
        <Link href="/" className="wordmark" aria-label={`${BRAND.full} home`}><Wordmark /></Link>
        <nav aria-label="Sections">
          <a href="#layers">Layers</a>
          <a href="#athletes">Athletes</a>
        </nav>
        <Link href="/dashboard" className="sbtn solid small"><span>Dashboard</span></Link>
      </header>

      <main>
        <StrataScene />

        <section className="lp-section athletes" id="athletes">
          <div className="lp-head">
            <h2>From first match to full career</h2>
            <p>{BRAND.owner} looks after the athlete. {BRAND.full} keeps the match evidence behind the middle of that journey.</p>
          </div>
          <div className="pathway">
            <svg viewBox="0 0 1200 420" aria-hidden="true">
              <defs><linearGradient id="swoosh"><stop offset="0" stopColor="#c6f411" /><stop offset=".55" stopColor="#14dcd2" /><stop offset="1" stopColor="#0aa7a6" /></linearGradient></defs>
              <path fill="url(#swoosh)" d="M10 318C190 372 420 340 640 262C830 194 1000 110 1196 -8C1010 130 850 216 664 286C430 372 180 392 10 318Z" />
            </svg>
            <ol>
              {PATHWAY.map((s) => (
                <li key={s.name} className={s.pro ? "pro" : undefined} style={{ ["--x" as string]: `${s.x / 12}%`, ["--y" as string]: `${s.y / 4.2}%` }}>
                  <b>{s.name}</b><span>{s.text}</span>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section className="wont" aria-labelledby="wont-title">
          <h2 id="wont-title">What it won’t do</h2>
          <dl>
            {PROMISES.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}
          </dl>
        </section>

        <section className="closing">
          {/* eslint-disable-next-line @next/next/no-img-element -- small static file; the CSP allows it as is */}
          <img src="/stratas-logo.webp" width={734} height={410} alt={BRAND.owner} loading="lazy" />
          <h2>Bring a match</h2>
          <Link href="/dashboard" className="sbtn solid big"><span>Open the dashboard</span></Link>
        </section>
      </main>
      <footer className="lp-foot"><span>{BRAND.full} by {BRAND.owner}</span></footer>
    </div>
  );
}

import { opponents } from "@/lib/sample-data";

const MIN_MATCHES = 2;

export default function Opponents() {
  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Opponent scouting · sample</p><h1 className="display">Opponents</h1></div>
        <button className="btn primary">+ Add opponent</button>
      </div>
      <section className="people">
        {opponents.map((o) => {
          const enough = o.matches >= MIN_MATCHES && o.tendency;
          return (
            <article className="panel person" key={o.id}>
              <header>
                <span className="avatar lg ivory">{o.id}</span>
                <span className={`chip ${o.conf === "medium" ? "lime" : o.conf === "insufficient" ? "dim" : ""}`}>{o.conf === "insufficient" ? "insufficient evidence" : `${o.conf} confidence`}</span>
              </header>
              <h2 className="display">{o.name}</h2>
              <div className="person-stats mono">
                <span><b>{o.record}</b> head-to-head</span>
                <span><b>{o.matches}</b> match{o.matches > 1 ? "es" : ""}</span>
                <span><b>{o.rallies}</b> rallies</span>
              </div>
              {enough ? (
                <div className="tendency"><p className="eyebrow">Recurring pattern</p><p>{o.tendency}</p></div>
              ) : (
                <div className="tendency locked">
                  <p className="eyebrow">Recurring pattern</p>
                  <p>{o.tendency ? `Early signal: ${o.tendency.toLowerCase()}.` : "No pattern yet."} Scouting reports unlock at {MIN_MATCHES} authorised matches.</p>
                </div>
              )}
            </article>
          );
        })}
      </section>
    </div>
  );
}

import { useState } from "react";
import { useResults } from "../lib/data.js";
import { summarize, metricList, bestOf, dirTxt } from "../lib/results.js";
import { f, MODELS, MCOL } from "../lib/format.js";
import { BarChart } from "../components/Charts.jsx";
import { Loading } from "../App.jsx";

export default function Home() {
  const { data: D, error } = useResults();
  return (
    <section className="view">
      <div className="hero">
        <div className="eyebrow">AI4009 Generative AI · Aman Malik, Muhammad Ahsen Tahir, Abdul Rehman</div>
        <h1>Fake patients that look real, stay useful and protect privacy</h1>
        <p className="lede">We trained a diffusion model (TabDiff) on 61,059 real diabetes hospital stays, then tested the patients it invents. Here you can try it yourself.</p>
      </div>
      {D ? <Verdicts D={D} /> : <Loading error={error} />}
      <div className="cta">
        <Card href="#predict" eyebrow="Try it" title="Predict readmission →" text="Enter a patient and see what our models predict." />
        <Card href="#generate" eyebrow="Try it" title="Generate a patient →" text="Watch a new record emerge from noise." />
        <Card href="#lab" eyebrow="Learn" title="How diffusion works →" text="Remove noise from a blank record, one step at a time." />
      </div>
      {D && <AllMetrics D={D} />}
    </section>
  );
}

const Card = ({ href, eyebrow, title, text }) => (
  <a href={href}><div className="panel"><div className="eyebrow">{eyebrow}</div><h3>{title}</h3><p className="note">{text}</p></div></a>
);

function Verdicts({ D }) {
  const { TD, REAL, ROWS } = summarize(D);
  const rel = m => (ROWS[m].util_auc / REAL.util_auc * 100).toFixed(0) + "%";
  const V = [
    { e: "Looks real", big: f(TD.c2st_auc, 2), u: "spot-the-fake score", pill: "Best of 3 models", txt: `At 0.5, a classifier can't tell our fake patients from real ones. CTGAN ${f(ROWS.CTGAN.c2st_auc, 2)} · TVAE ${f(ROWS.TVAE.c2st_auc, 2)}` },
    { e: "Useful", big: rel("TabDiff"), u: "of real-data accuracy", pill: "Best of 3 models", txt: `How well a readmission model does when we train it only on fake patients. CTGAN ${rel("CTGAN")} · TVAE ${rel("TVAE")}` },
    { e: "Private", big: f(TD.dcr_mia_auc, 2), u: "attack score", pill: "No copied patients", txt: "At 0.5, an attacker can only guess who was in our training data." },
  ];
  return (
    <div className="verdicts">
      {V.map(v => (
        <div className="verdict" key={v.e}>
          <div className="eyebrow">{v.e}</div>
          <div className="big">{v.big}<span>{v.u}</span></div>
          <span className="pill good">● {v.pill}</span>
          <p className="note">{v.txt}</p>
        </div>
      ))}
    </div>
  );
}

function AllMetrics({ D }) {
  const { SD, REAL, ROWS } = summarize(D);
  const METRICS = metricList(REAL);
  const [cur, setCur] = useState("c2st_auc");
  const mt = METRICS.find(x => x.k === cur);
  const refs = [];
  if (mt.dir === "half") refs.push({ y: 0.5, label: "ideal 0.5" });
  if (mt.ref != null) refs.push({ y: mt.ref, label: `real data ${f(mt.ref)}` });
  if (mt.dir === "hi" && !mt.k.startsWith("util")) refs.push({ y: 1, label: "ideal 1" });
  const vals = MODELS.map(m => ROWS[m][mt.k]);
  const mx = Math.max(...vals, ...refs.map(r => r.y));
  return (
    <details className="more">
      <summary>All metrics</summary>
      <div className="grid2" style={{ alignItems: "start", marginTop: 14 }}>
        <div className="tscroll">
          <table>
            <thead><tr><th>Metric</th><th>Goal</th>{MODELS.map(m => <th key={m}>{m}</th>)}</tr></thead>
            <tbody>
              {METRICS.map(x => {
                const b = bestOf(ROWS, x), go = () => setCur(x.k);
                return (
                  <tr key={x.k} className={`clickable${x.k === cur ? " sel" : ""}`} tabIndex={0} onClick={go}
                    onKeyDown={e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }}>
                    <td>{x.n}</td><td className="mono">{dirTxt[x.dir]}</td>
                    {MODELS.map(m => (
                      <td key={m} className={`mono${m === b ? " best" : ""}`}>{f(ROWS[m][x.k])}{m === "TabDiff" && <span className="note"> ±{f(SD[x.k], 3)}</span>}</td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div style={{ display: "grid", gap: 8 }}>
          <h3>{mt.n} · {mt.g}</h3>
          <p className="note">{mt.d}</p>
          <BarChart cats={MODELS} h={240} yMax={mx * 1.1} refs={refs} label={mt.n}
            series={[{ name: mt.n, color: "var(--s1)", colors: MODELS.map(m => MCOL[m]), vals, err: [SD[mt.k], 0, 0] }]} />
        </div>
      </div>
    </details>
  );
}

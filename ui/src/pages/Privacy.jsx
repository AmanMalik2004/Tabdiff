// Results › Privacy: membership-attack scores for our model and reference classifiers.
import { useState } from "react";
import { useResults } from "../lib/data.js";
import { summarize, leakRows, OMEGAS } from "../lib/results.js";
import { f } from "../lib/format.js";
import { BarChart, LineChart } from "../components/Charts.jsx";
import { Sw } from "../components/Tooltip.jsx";
import Seg from "../components/Seg.jsx";
import { Loading, SubNav } from "../App.jsx";

export default function Privacy() {
  const { data: D, error } = useResults();
  return (
    <section className="view">
      <SubNav view="privacy" />
      <div className="hero">
        <h2>No patient is leaked</h2>
        <p className="lede">Imagine an attacker trying to tell who was in our training data. A score of 0.5 means they are only guessing. Everything from our model stays at 0.5; only a model we over-fitted on purpose leaks.</p>
      </div>
      {D ? <Body D={D} /> : <Loading error={error} />}
    </section>
  );
}

function Body({ D }) {
  const { TD } = summarize(D);
  const L = leakRows(D, "mean");
  const ch = [["Fake patients", TD.dcr_mia_auc], ["Imputation ω=0", L[0].mia], ["Imputation ω=4", L[5].mia], ["Classifier", D.ref_att.default[2]], ["Overfit model", D.ref_att.overfit[2]]];
  return (
    <>
      <div className="panel">
        <div style={{ maxWidth: 760, width: "100%", marginInline: "auto" }}>
          <BarChart cats={ch.map(c => c[0])} yMin={0.45} yMax={0.82} refs={[{ y: 0.5 }]} h={280} label="Attack AUC"
            series={[{ name: "Attack AUC", color: "var(--s1)", colors: ch.map((c, i) => i === 4 ? "var(--s2)" : "var(--s1)"), vals: ch.map(c => c[1]) }]} />
        </div>
        <p className="note">Attack score for each source. The dashed line at 0.5 means the attacker is only guessing. The orange bar is a model we over-fitted on purpose, to show what a real leak looks like.</p>
      </div>
      <Omega D={D} />
      <Training D={D} />
    </>
  );
}

function Omega({ D }) {
  const [wIdx, setW] = useState(0);
  const [seed, setSeed] = useState("mean");
  const L = leakRows(D, seed), w = OMEGAS[wIdx], r = L[wIdx], sig = r.glo > 0;
  const tiles = [
    ["Imputation AUC, members", f(r.am), "Training patients"],
    ["Imputation AUC, non-members", f(r.an), "Unseen patients"],
    ["Membership attack AUC", f(r.mia), <>95% CI {f(r.mlo)}–{f(r.mhi)} · gap {f(r.gap, 3)} <span className={`pill ${sig ? "warn" : "good"}`} style={{ marginLeft: 6 }}>{sig ? "gap > 0, CI excludes 0" : "gap CI includes 0"}</span></>],
  ];
  return (
    <details className="more panel">
      <summary>Explore the guidance weight ω</summary>
      <div style={{ display: "grid", gap: 14, marginTop: 12 }}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div className="row" style={{ gap: 14 }}><span className="note">ω</span><span className="tbig" style={{ fontSize: 30 }}>{w}</span></div>
          <Seg label="Seed" options={[["mean", "Mean"], ["0", "Seed 0"], ["1", "Seed 1"], ["2", "Seed 2"]]} value={seed} onChange={setSeed} />
        </div>
        <input type="range" id="wslider" min="0" max="5" step="1" value={wIdx} onChange={e => setW(+e.target.value)} aria-label="Guidance weight" />
        <div className="grid3">{tiles.map(x => <div className="verdict" key={x[0]}><div className="eyebrow">{x[0]}</div><div className="big">{x[1]}</div><p className="note">{x[2]}</p></div>)}</div>
        <div className="grid2">
          <div>
            <h3>Prediction quality</h3>
            <LineChart series={[{ name: "members", color: "var(--s1)", pts: L.map(x => [x.w, x.am]) }, { name: "non-members", color: "var(--s2)", pts: L.map(x => [x.w, x.an]) }]}
              markers xTicks={OMEGAS} xTipFmt={v => "ω = " + v} vline={w} h={240} yDomain={[0.63, 0.70]} label="Imputation AUC" />
            <div className="legend"><span><Sw color="var(--s1)" />training patients</span><span><Sw color="var(--s2)" />new patients</span></div>
          </div>
          <div>
            <h3>Attack AUC</h3>
            <LineChart series={[{ name: "MIA AUC", color: "var(--s1)", pts: L.map(x => [x.w, x.mia]), band: L.map(x => [x.w, x.mlo, x.mhi]) }]}
              markers xTicks={OMEGAS} xTipFmt={v => "ω = " + v} vline={w} h={240} yDomain={[0.49, 0.53]} refs={[{ y: 0.5, label: "chance" }]} label="Attack AUC" />
          </div>
        </div>
      </div>
    </details>
  );
}

function Training({ D }) {
  const [k, setK] = useState("mia_auc");
  const cols = { 0: "var(--s1)", 0.6: "var(--s2)", 4: "var(--s3)" };
  return (
    <details className="more panel">
      <summary>Leakage over training, and the official-code comparison</summary>
      <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
        <div style={{ display: "grid", gap: 10 }}>
          <Seg label="Metric" options={[["mia_auc", "Attack AUC"], ["gap", "Member gap"]]} value={k} onChange={setK} />
          <LineChart series={[0, 0.6, 4].map(w => ({ name: "ω = " + w, color: cols[w], pts: D.len.filter(r => r.omega === w).map(r => [r.frac * 100, r[k]]) }))}
            markers xTicks={[25, 50, 75, 100]} xFmt={v => v + "%"} xLabel="% of training" h={240} refs={k === "mia_auc" ? [{ y: 0.5, label: "chance" }] : [{ y: 0, label: "no gap" }]} label="Leakage over training" />
          <div className="legend">{[0, 0.6, 4].map(w => <span key={w}><Sw color={cols[w]} />ω = {w}</span>)}</div>
        </div>
        <div className="tscroll">
          <table>
            <thead><tr><th>Quantity</th><th>Official code</th><th>Ours (FULL)</th></tr></thead>
            <tbody>{D.official.map(r => <tr key={r[0]}><td>{r[0]}</td><td className="mono">{f(r[1], 2)}</td><td className="mono">{f(r[2], 3)}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
    </details>
  );
}

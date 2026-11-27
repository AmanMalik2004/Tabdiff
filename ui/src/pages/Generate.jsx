// Generate: the trained model samples new patients from pure noise, step by step.
import { useEffect, useRef, useState } from "react";
import { useMeta, E } from "../lib/data.js";
import { ensureModel, runJob, cancelJobs, isLoaded } from "../lib/engineClient.js";
import { ageLbl, featVec, icdLabel, lbl, nearest, pct, show } from "../lib/format.js";
import Cells from "../components/Cells.jsx";
import { Loading } from "../App.jsx";

export default function Generate() {
  const { data, error } = useMeta();
  return (
    <section className="view">
      <div className="hero">
        <h2>Watch a patient being generated</h2>
        <p className="lede">Press the button and watch our trained model start from pure noise and fill in all 37 columns, one step at a time.</p>
      </div>
      {data ? <GenerateBody meta={data.meta} gbm={data.gbm} /> : <Loading error={error} what="model files" />}
    </section>
  );
}

function GenerateBody({ meta, gbm }) {
  const [B, setB] = useState(1), [steps, setSteps] = useState(25), [delay, setDelay] = useState(150);
  const [live, setLive] = useState(null);       // {rows, prev, step, steps, hidden}
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("");
  const [made, setMade] = useState([]);          // generated rows, newest first
  const [cmp, setCmp] = useState(null);
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; cancelJobs(); }; }, []);

  const run = async () => {
    if (running) { cancelJobs(); return; }
    setRunning(true);
    try { if (!isLoaded("learned")) setStatus("Loading the model (about 5 MB, first time only)…"); await ensureModel("learned"); }
    catch { setStatus("Could not load the model. Reload the page and try again."); setRunning(false); return; }
    setStatus("");
    let prev = null;
    runJob({ type: "sample", model: "learned", B, steps, gamma: 0.1, delay }, d => {
      if (!mounted.current) return;
      if (d.type === "step") {
        const fin = d.step === d.steps;
        const rows = Array.from({ length: B }, (_, b) => ({
          nums: meta.num.map((c, j) => E.decodeNum(meta, j, fin ? d.xn[b * 9 + j] : d.D[b * 9 + j])),
          cats: meta.cat.map((c, j) => { const v = d.xc[b * 28 + j]; return v >= meta.cards[j] ? null : meta.vocab[c][v]; }),
          sigs: fin ? meta.num.map(() => 0) : meta.num.map((c, j) => d.sig[b * 9 + j]),
        }));
        const hidden = rows.reduce((a, r) => a + r.cats.filter(v => v === null).length, 0) / B;
        setLive({ rows, prev: d.step === 0 ? null : prev, step: d.step, steps: d.steps, hidden });
        prev = rows;
        if (fin) setMade(m => rows.map(r => r.nums.map(String).concat(r.cats.map(String))).concat(m));
      } else {
        setRunning(false);
        if (d.type === "cancelled") setStatus("Stopped.");
      }
    });
  };

  const done = live && live.step === live.steps;
  return (
    <div style={{ display: "grid", gap: 20 }}>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <button className="btn primary" onClick={run}>{running ? "Stop" : made.length ? "Generate another" : "Generate a patient"}</button>
          <span className="note" role="status">{status}</span>
        </div>
        <div className="meter" aria-hidden="true"><i style={{ width: live ? (live.step / live.steps * 100) + "%" : "0%" }} /></div>
        <div className="note">{live ? (done ? "Done." : `Step ${live.step} of ${live.steps} · ${Math.round(live.hidden)} of 28 categories still hidden`) : ""}</div>
        <div style={{ display: "grid", gap: 14 }}>
          {live ? live.rows.map((r, b) => <Cells key={b} meta={meta} nums={r.nums} sigs={r.sigs} cats={r.cats} prevCats={live.prev && live.prev[b].cats} />)
            : <p className="note">Press the button to start.</p>}
        </div>
        <details className="more">
          <summary>Settings</summary>
          <div className="ctlrow" style={{ marginTop: 12 }}>
            <label className="ctl" htmlFor="genB">Patients<select id="genB" value={B} disabled={running} onChange={e => setB(+e.target.value)}>{[1, 2, 3].map(v => <option key={v}>{v}</option>)}</select></label>
            <label className="ctl" htmlFor="genSteps">Steps<select id="genSteps" value={steps} disabled={running} onChange={e => setSteps(+e.target.value)}>{[10, 25, 50].map(v => <option key={v}>{v}</option>)}</select></label>
            <label className="ctl" htmlFor="genSlow">Speed<select id="genSlow" value={delay} disabled={running} onChange={e => setDelay(+e.target.value)}><option value={0}>Fast</option><option value={150}>Slow motion</option></select></label>
          </div>
        </details>
      </div>
      {made.length > 0 && <History meta={meta} gbm={gbm} made={made} cmp={cmp} setCmp={setCmp} />}
    </div>
  );
}

function History({ meta, gbm, made, cmp, setCmp }) {
  const ALL = meta.num.concat(meta.cat), g = (r, c) => r[ALL.indexOf(c)];
  const rows = made.map(r => ({ r, nn: nearest(meta, r), p: E.gbmProb(gbm.real, featVec(meta, r)) }));
  return (
    <div className="panel">
      <h3>Your generated patients</h3>
      <div className="tscroll">
        <table>
          <thead><tr><th>#</th><th>Age</th><th>Gender</th><th>Main diagnosis</th><th>Readmitted</th><th>Risk</th><th>Closest real patient</th></tr></thead>
          <tbody>
            {rows.map(({ r, nn, p }, i) => {
              const dg = g(r, "diag_1");
              return (
                <tr key={made.length - i}>
                  <td className="mono">{made.length - i}</td><td>{ageLbl(+g(r, "age"))}</td><td>{g(r, "gender")}</td>
                  <td>{dg}{icdLabel(dg) && <span className="note"> {icdLabel(dg)}</span>}</td>
                  <td>{show("readmitted", g(r, "readmitted"))}</td><td className="mono">{pct(p)}</td>
                  <td><span className={`chip ${nn.d < 0.02 ? "bad" : "okc"}`}>{nn.d < 0.02 ? "very close" : "not a copy"}</span> <button className="btn sm" onClick={() => setCmp(i)}>Compare</button></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {cmp != null && rows[cmp] && <Compare meta={meta} n={made.length - cmp} r={rows[cmp].r} nn={rows[cmp].nn} onClose={() => setCmp(null)} />}
    </div>
  );
}

function Compare({ meta, n, r, nn, onClose }) {
  const ALL = meta.num.concat(meta.cat);
  const same = ALL.filter((c, j) => String(r[j]) === String(nn.row[j])).length;
  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginTop: 14 }}><h3>Patient {n} vs the most similar real patient</h3><button className="btn sm" onClick={onClose}>Close</button></div>
      <p className="note">{same} of 37 values match. The highlighted rows differ, so you're looking at a new patient, not a copy.</p>
      <div className="tscroll" style={{ maxHeight: 380 }}>
        <table>
          <thead><tr><th>Column</th><th>Generated</th><th>Closest real</th></tr></thead>
          <tbody>{ALL.map((c, j) => {
            const eq = String(r[j]) === String(nn.row[j]);
            return <tr key={c} className={eq ? "" : "diff"}><td>{lbl(c)}</td><td className="mono">{show(c, r[j])}</td><td className="mono">{show(c, nn.row[j])}</td></tr>;
          })}</tbody>
        </table>
      </div>
    </div>
  );
}

// Predict: two answers for a patient you edit. Answer 1 is a gradient-boosting classifier (instant);
// answer 2 is TabDiff imputing the hidden Readmitted column several times from noise.
import { useMemo, useRef, useState, useEffect } from "react";
import { useMeta, E } from "../lib/data.js";
import { ensureModel, runJob, cancelJobs, isLoaded } from "../lib/engineClient.js";
import { ageLbl, codeLabel, featVec, icdLabel, lbl, pct, show } from "../lib/format.js";
import { Loading } from "../App.jsx";

const KEY = ["age", "gender", "time_in_hospital", "number_inpatient", "number_emergency", "num_medications", "number_diagnoses", "diag_1", "A1Cresult", "insulin"];
const MEDIAN = { num_lab_procedures: 44, num_medications: 15, number_outpatient: 0, number_emergency: 0, number_inpatient: 0, age: 6, time_in_hospital: 4, num_procedures: 1, number_diagnoses: 8 };
const TYPICAL_NOTE = "This is a typical patient: every field starts at its most common value in our data. Change anything you like.";

const typicalRow = meta => meta.num.map(c => String(MEDIAN[c])).concat(meta.cat.map(c => c === "readmitted" ? "0" : meta.vocab[c][0]));
const diagText = x => `${x}${icdLabel(x) ? " · " + icdLabel(x) : ""}`;

export default function Predict() {
  const { data, error } = useMeta();
  return (
    <section className="view">
      <div className="hero">
        <h2>Will this patient be readmitted?</h2>
        <p className="lede">Edit the patient on the left and you get two answers: one from a standard classifier right away, and one from TabDiff itself when you press the button.</p>
      </div>
      {data ? <PredictBody meta={data.meta} gbm={data.gbm} /> : <Loading error={error} what="model files" />}
      <p className="note">Here "Readmitted" means the patient came back to hospital at any later time. Please treat this as a course demo, not a clinical tool.</p>
    </section>
  );
}

function PredictBody({ meta, gbm }) {
  const [row, setRow] = useState(() => typicalRow(meta));
  const [truth, setTruth] = useState(null);
  const [note, setNote] = useState(TYPICAL_NOTE);
  const set = (c, v) => setRow(r => { const n = r.slice(); n[meta.num.concat(meta.cat).indexOf(c)] = v; return n; });

  // clamp numbers into the training range
  const clean = useMemo(() => row.map((v, j) => {
    if (j >= 9) return v;
    let x = Math.round(+v); if (!Number.isFinite(x)) x = meta.lo[j];
    return String(Math.min(meta.hi[j], Math.max(meta.lo[j], x)));
  }), [row, meta]);
  const x = useMemo(() => featVec(meta, clean), [clean, meta]);
  const pReal = E.gbmProb(gbm.real, x), pSyn = E.gbmProb(gbm.synthetic, x);

  const loadRandom = () => { const r = meta.test_rows[Math.floor(Math.random() * meta.test_rows.length)]; setRow(r.map(String)); setTruth(r.map(String)); setNote("This is a real patient our models never saw. You can see the true outcome on the right."); };
  const reset = () => { setRow(typicalRow(meta)); setTruth(null); setNote(TYPICAL_NOTE); };
  const showTruth = truth && truth.slice(0, 36).join("|") === clean.slice(0, 36).join("|");

  return (
    <div className="predlayout">
      <div className="panel">
        <div className="row"><button className="btn primary" onClick={loadRandom}>Random real patient</button><button className="btn" onClick={reset}>Reset</button></div>
        <p className="note">{note}</p>
        <PatientForm meta={meta} row={row} set={set} />
      </div>
      <div style={{ display: "grid", gap: 20, alignContent: "start", minWidth: 0 }}>
        <div className="panel">
          <div className="eyebrow">Answer 1 · Standard classifier</div>
          <BigNum p={pReal} />
          <div className="gbar"><i className="gfill" style={{ width: pReal * 100 + "%", background: pReal >= 0.5 ? "var(--s2)" : "var(--s3)" }} /><b className="gmid" /></div>
          <p className="note">We trained this gradient-boosted tree model on 61,059 real patients. It updates as you edit.</p>
          <p className="note">We also trained the same classifier only on TabDiff's <b>fake</b> patients. It says <b>{pct(pSyn)}</b>. If the two numbers are close, the fake data taught it what the real data did.</p>
          {showTruth && (() => { const y = truth[36] === "1", ok = (pReal >= 0.5) === y;
            return <div className="truth">Actual outcome: <b>{y ? "readmitted" : "not readmitted"}</b> · prediction <b className={ok ? "ok" : "bad"}>{ok ? "correct" : "wrong"}</b></div>; })()}
          <h3 style={{ marginTop: 6 }}>Main reasons</h3>
          <Reasons meta={meta} gbm={gbm} x={x} />
        </div>
        <AskTabDiff meta={meta} row={clean} />
      </div>
    </div>
  );
}

function BigNum({ p, extra }) {
  return (
    <div className="bignum">
      <span className="gnum">{pct(p)}</span>
      <span className={`gverdict ${p >= 0.5 ? "hi" : "lo"}`}>{p >= 0.5 ? "likely readmitted" : "likely not readmitted"}{extra}</span>
    </div>
  );
}

function PatientForm({ meta, row, set }) {
  const ALL = meta.num.concat(meta.cat);
  const rest = ALL.filter(c => c !== "readmitted" && !KEY.includes(c));
  const fld = c => (
    <label className="fld" htmlFor={"pf-" + c} key={c}>
      <span>{lbl(c)}</span>
      <Control meta={meta} c={c} value={row[ALL.indexOf(c)]} onChange={v => set(c, v)} />
    </label>
  );
  return (
    <div>
      <div className="fgrid">{KEY.map(fld)}</div>
      <details className="more"><summary>{rest.length} more fields</summary><div className="fgrid" style={{ marginTop: 12 }}>{rest.map(fld)}</div></details>
    </div>
  );
}

function Control({ meta, c, value, onChange }) {
  const id = "pf-" + c, j = meta.num.indexOf(c);
  if (c === "age") return <select id={id} value={value} onChange={e => onChange(e.target.value)}>{Array.from({ length: 10 }, (_, a) => <option key={a} value={a}>{ageLbl(a)}</option>)}</select>;
  if (j >= 0) return (
    <div className="numin">
      <input type="range" aria-label={lbl(c)} min={meta.lo[j]} max={meta.hi[j]} step="1" value={value} onChange={e => onChange(e.target.value)} />
      <input type="number" id={id} min={meta.lo[j]} max={meta.hi[j]} step="1" value={value} onChange={e => onChange(e.target.value)} />
    </div>
  );
  const v = meta.vocab[c];
  if (c.startsWith("diag_")) {
    const opts = v.slice(0, 40); if (!opts.includes(value)) opts.push(value);
    return <select id={id} value={value} onChange={e => onChange(e.target.value)}>{opts.map(x => <option key={x} value={x}>{diagText(x)}</option>)}</select>;
  }
  return <select id={id} value={value} onChange={e => onChange(e.target.value)}>{v.map(x => <option key={x} value={x}>{codeLabel(c, x) || x}</option>)}</select>;
}

function Reasons({ meta, gbm, x }) {
  const contrib = E.gbmContrib(gbm.real, x);
  const items = meta.feats.map((n, i) => ({ n, v: contrib[i], x: x[i] })).filter(o => Math.abs(o.v) > 0.02).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 3);
  if (!items.length) return <p className="note">No single field moves this prediction much.</p>;
  return items.map(o => {
    const j = meta.num.indexOf(o.n), raw = j >= 0 ? o.x : (meta.vocab[o.n][o.x] ?? "?");
    const val = j >= 0 ? show(o.n, raw) : (codeLabel(o.n, raw) || raw);
    return (
      <div key={o.n} className={`reason ${o.v > 0 ? "up" : "down"}`}>
        <span className="arrow">{o.v > 0 ? "▲" : "▼"}</span>
        <span>{lbl(o.n)}: <b>{val}</b></span>
        <span className="note">{o.v > 0 ? "raises" : "lowers"} risk</span>
      </div>
    );
  });
}

function AskTabDiff({ meta, row }) {
  const [K, setK] = useState(8), [steps, setSteps] = useState(15), [delay, setDelay] = useState(120), [w, setW] = useState(1);
  const [grid, setGrid] = useState([]);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("");
  const [result, setResult] = useState(null); // {p, yes, K, key}
  const key = row.join("|");
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; cancelJobs(); }; }, []);

  const run = async () => {
    if (running) { cancelJobs(); return; }
    setRunning(true); setResult(null);
    try {
      if (!isLoaded("learned") || !isLoaded("y")) setStatus("Loading the model (about 5 MB, first time only)…");
      await ensureModel("learned"); await ensureModel("y");
    } catch { setStatus("Could not load the model. Reload the page and try again."); setRunning(false); return; }
    const xn0 = meta.num.map((c, j) => E.qtForward(meta, j, +row[j]));
    const xc0 = meta.cat.map((c, j) => Math.max(0, meta.vocab[c].indexOf(String(row[9 + j]))));
    const g = Array.from({ length: K }, () => []);
    setGrid(g.map(r => r.slice()));
    runJob({ type: "impute", model: "learned", xn0, xc0, K, steps, w, delay }, d => {
      if (!mounted.current) return;
      if (d.type === "step") {
        if (d.step > 0) d.yc.forEach((v, b) => g[b].push(v));
        setGrid(g.map(r => r.slice())); setStatus(`Step ${d.step} of ${steps}`);
      } else {
        setRunning(false);
        if (d.type === "done") { const yes = g.filter(r => r.at(-1) === 1).length; setResult({ p: yes / K, yes, K, key }); setStatus(""); }
        else setStatus("Stopped.");
      }
    });
  };

  const cols = steps;
  return (
    <div className="panel">
      <div className="eyebrow">Answer 2 · TabDiff itself</div>
      <p className="note">TabDiff makes patients; we never trained it to predict. Here we keep your 36 fields, hide <b>Readmitted</b> and let TabDiff fill it in from noise. We repeat this {K} times with different random noise, because a single try can land either way. Each row below is one try, ending on <span className="chip one">yes</span> or <span className="chip zero">no</span>. The % tells you how many tries said yes.</p>
      <div className="row"><button className="btn primary" onClick={run}>{running ? "Stop" : result ? "Run again" : "Ask TabDiff"}</button><span className="note" role="status">{status}</span></div>
      <div className="chains" aria-label="Tries by denoising step" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0,1fr))` }}>
        {Array.from({ length: grid.length || K }, (_, b) => Array.from({ length: steps }, (_, s) => {
          const v = grid[b] && grid[b][s];
          return <i key={b + "-" + s} className={`ch ${v === undefined ? "e" : v === 2 ? "m" : v === 1 ? "one" : "zero"}`} />;
        }))}
      </div>
      {result && result.key === key && <BigNum p={result.p} extra={` · ${result.yes} of ${result.K} tries said yes`} />}
      <details className="more">
        <summary>Settings</summary>
        <div className="ctlrow" style={{ marginTop: 12 }}>
          <label className="ctl" htmlFor="impK">Tries<select id="impK" value={K} disabled={running} onChange={e => { setK(+e.target.value); setGrid([]); }}>{[4, 8, 16].map(v => <option key={v}>{v}</option>)}</select></label>
          <label className="ctl" htmlFor="impSteps">Denoising steps<select id="impSteps" value={steps} disabled={running} onChange={e => { setSteps(+e.target.value); setGrid([]); }}>{[10, 15, 25, 50].map(v => <option key={v}>{v}</option>)}</select></label>
          <label className="ctl" htmlFor="impSlow">Speed<select id="impSlow" value={delay} onChange={e => setDelay(+e.target.value)}><option value={0}>Fast</option><option value={120}>Slow motion</option></select></label>
          <label className="ctl" htmlFor="impW" style={{ minWidth: 140 }}>Guidance strength {w}<input type="range" id="impW" min="0" max="4" step="0.5" value={w} onChange={e => setW(+e.target.value)} /></label>
        </div>
      </details>
    </div>
  );
}

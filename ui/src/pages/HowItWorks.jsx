// How it works: the record starts as pure noise; "Remove noise" runs the real trained model,
// "Add noise" blurs the result again, and removing noise a second time makes a different patient.
import { useEffect, useRef, useState } from "react";
import { useMeta, E } from "../lib/data.js";
import { ensureModel, runJob, cancelJobs, isLoaded } from "../lib/engineClient.js";
import { nearest, reduceMotion } from "../lib/format.js";
import Cells from "../components/Cells.jsx";
import { Loading } from "../App.jsx";

const randn = () => { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const sigma7 = t => { const a = Math.pow(0.002, 1 / 7), b = Math.pow(80, 1 / 7); return Math.pow(a + t * (b - a), 7); };

export default function HowItWorks() {
  const { data, error } = useMeta();
  return (
    <section className="view">
      <div className="hero">
        <h2>How diffusion works</h2>
        <p className="lede">You start with a record of pure noise. Press <b>Remove noise</b> and watch our trained model clean it up, step by step, into a patient.</p>
      </div>
      {data ? <Lab meta={data.meta} /> : <Loading error={error} what="model files" />}
      <details className="more">
        <summary>Why doesn't it bring back the same patient?</summary>
        <p className="note" style={{ marginTop: 10 }}>Once you add full noise, nothing of the original patient is left. During training our model saw real patients at every noise level and learned what realistic values look like. So when you remove the noise, you get a new patient that follows the patterns of the 61,059 real ones.</p>
      </details>
    </section>
  );
}

function pureNoise(meta) {
  return { nums: meta.num.map((c, j) => E.decodeNum(meta, j, randn())), sigs: meta.num.map(() => 80), cats: meta.cat.map(() => null), prev: null };
}

function Lab({ meta }) {
  const [view, setView] = useState(() => pureNoise(meta));
  const [t, setT] = useState(1);
  const [noisy, setNoisy] = useState(true);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("Pure noise. None of these values belong to a patient yet.");
  const [result, setResult] = useState(null);
  const cur = useRef(null), mounted = useRef(true), raf = useRef(0);

  useEffect(() => {
    mounted.current = true;
    ensureModel("learned").catch(() => {});   // start loading the weights in the background
    return () => { mounted.current = false; cancelJobs(); cancelAnimationFrame(raf.current); };
  }, []);

  const removeNoise = async () => {
    if (running || !noisy) return;
    setRunning(true); setResult(null);
    try { if (!isLoaded("learned")) setStatus("Loading the model (about 5 MB, first time only)…"); await ensureModel("learned"); }
    catch { setStatus("Could not load the model. Reload the page and try again."); setRunning(false); return; }
    let prevCats = null, final = null;
    runJob({ type: "sample", model: "learned", B: 1, steps: 25, gamma: 0.1, delay: reduceMotion() ? 0 : 140 }, d => {
      if (!mounted.current) return;
      if (d.type === "step") {
        const fin = d.step === d.steps;
        const nums = meta.num.map((c, j) => E.decodeNum(meta, j, fin ? d.xn[j] : d.D[j]));
        const cats = meta.cat.map((c, j) => { const v = d.xc[j]; return v >= meta.cards[j] ? null : meta.vocab[c][v]; });
        setView({ nums, cats, sigs: fin ? meta.num.map(() => 0) : d.sig.slice(0, 9), prev: prevCats });
        prevCats = cats;
        setT(fin ? 0 : d.t);
        setStatus(fin ? "" : `Removing noise · step ${d.step} of ${d.steps} · ${cats.filter(v => v === null).length} of 28 categories still hidden`);
        if (fin) final = nums.map(String).concat(cats.map(String));
      } else {
        setRunning(false);
        if (d.type === "done" && final) finish(final); else setStatus("Stopped.");
      }
    });
  };

  const finish = r => {
    const nn = nearest(meta, r);
    const same = nn.row.filter((v, j) => String(v) === String(r[j])).length;
    const before = cur.current;
    cur.current = r; setNoisy(false);
    const changed = before ? r.filter((v, j) => String(v) !== String(before[j])).length : null;
    setResult({ same, changed });
  };

  const addNoise = () => {
    if (running || noisy || !cur.current) return;
    setRunning(true); setResult(null);
    const x0 = cur.current, z0 = meta.num.map((c, j) => E.qtForward(meta, j, +x0[j])), eps = meta.num.map(randn), u = meta.cat.map(() => Math.random());
    const frame = tt => {
      const s = sigma7(tt);
      setView({ nums: meta.num.map((c, j) => E.decodeNum(meta, j, z0[j] + s * eps[j])), sigs: meta.num.map(() => s), cats: meta.cat.map((c, j) => u[j] < tt ? null : String(x0[9 + j])), prev: null });
      setT(tt);
    };
    const end = () => { frame(1); setRunning(false); setNoisy(true); setStatus("Pure noise again. Press Remove noise to see what the model makes this time."); };
    if (reduceMotion()) { end(); return; }
    setStatus("Adding noise…");
    const T0 = performance.now(), dur = 2600;
    const step = now => { if (!mounted.current) return; const p = Math.min(1, (now - T0) / dur); if (p < 1) { frame(p); raf.current = requestAnimationFrame(step); } else end(); };
    raf.current = requestAnimationFrame(step);
  };

  return (
    <div className="panel">
      <div className="labbar">
        <div><div className="note">Noise level</div><div className="tbig">{t.toFixed(2)}</div></div>
        <div className="meter big" aria-hidden="true"><i style={{ width: (t * 100).toFixed(1) + "%" }} /></div>
      </div>
      <div className="row">
        <button className={`btn${noisy ? " primary" : ""}`} disabled={running || !noisy} onClick={removeNoise}>Remove noise</button>
        <button className={`btn${!noisy ? " primary" : ""}`} disabled={running || noisy || !cur.current} onClick={addNoise}>Add noise</button>
        <span className="note" role="status">{status}</span>
      </div>
      <Cells meta={meta} nums={view.nums} sigs={view.sigs} cats={view.cats} prevCats={view.prev} />
      {result && (
        <p className="labresult">
          <b>You just made a new patient.</b> The most similar of 3,000 real training patients matches {result.same} of 37 values, so it isn't a copy of anyone.
          {result.changed == null
            ? <> Press <b>Add noise</b> to blur it again, then remove the noise once more.</>
            : <> It also differs from the patient you just noised in {result.changed} of 37 values. Your noise erased that patient completely, so the model invents a fresh one every time.</>}
        </p>
      )}
    </div>
  );
}

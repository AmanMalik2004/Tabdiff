// Results › Looks real? Per-column distributions and numeric correlations, real vs each generator.
import { useState } from "react";
import { useResults } from "../lib/data.js";
import { ageLbl, f, MODELS, MCOL } from "../lib/format.js";
import { BarChart, LineChart } from "../components/Charts.jsx";
import { tip, Sw } from "../components/Tooltip.jsx";
import Seg from "../components/Seg.jsx";
import { Loading, SubNav } from "../App.jsx";

export default function Fidelity() {
  const { data: D, error } = useResults();
  return (
    <section className="view">
      <SubNav view="fidelity" />
      <div className="hero">
        <h2>Does the synthetic data look real?</h2>
        <p className="lede">Pick a column and compare real patients with each generator. You will see TabDiff (blue) follow the real data (grey) most closely.</p>
      </div>
      {D ? <><Columns D={D} /><Correlations D={D} /></> : <Loading error={error} />}
    </section>
  );
}

function Columns({ D }) {
  const ALL = D.num.concat(D.cat);
  const [col, setCol] = useState("num_medications");
  const [sort, setSort] = useState("order");
  const [shown, setShown] = useState({ Real: true, TabDiff: true, CTGAN: true, TVAE: true });
  const cols = sort === "gap" ? ALL.slice().sort((a, b) => D.cols[a].score.TabDiff - D.cols[b].score.TabDiff) : ALL;
  const best = c => { const s = D.cols[c].score; return MODELS.reduce((a, m) => s[m] > s[a] ? m : a, "TabDiff"); };
  const C = D.cols[col], ms = ["Real", ...MODELS].filter(m => shown[m]);

  let chart = null;
  if (ms.length) {
    if (C.type === "num") {
      const e = C.edges, mids = e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2), intBins = (e[1] - e[0]) === 1;
      const binLbl = i => intBins ? (col === "age" ? ageLbl(e[i]) : String(e[i])) : `${e[i].toFixed(1)}–${e[i + 1].toFixed(1)}`;
      chart = intBins && e.length <= 16
        ? <BarChart cats={mids.map((_, i) => binLbl(i))} series={ms.map(m => ({ name: m, color: MCOL[m], vals: C.dist[m] }))} tFmt={v => (v * 100).toFixed(1) + "%"} yFmt={v => (v * 100).toFixed(0) + "%"} h={300} rot={col === "age"} label={col} />
        : <LineChart series={ms.map(m => ({ name: m, color: MCOL[m], w: m === "Real" ? 3 : 2, pts: mids.map((x, i) => [i, C.dist[m][i]]) }))}
            xTicks={mids.map((_, i) => i).filter(i => i % Math.ceil(mids.length / 8) === 0)} xFmt={i => Math.round(e[i])} xTipFmt={i => "bin " + binLbl(i)}
            tFmt={v => (v * 100).toFixed(2) + "%"} yFmt={v => (v * 100).toFixed(0) + "%"} h={300} yDomain={[0, Math.max(...ms.flatMap(m => C.dist[m])) * 1.08]} label={col} />;
    } else {
      chart = <BarChart cats={C.cats} series={ms.map(m => ({ name: m, color: MCOL[m], vals: C.dist[m] }))} tFmt={v => (v * 100).toFixed(2) + "%"} yFmt={v => (v * 100).toFixed(0) + "%"} h={300} rot label={col} />;
    }
  }

  return (
    <div className="fidlayout">
      <div className="panel" style={{ padding: 14, alignContent: "start" }}>
        <Seg label="Sort columns" options={[["order", "All columns"], ["gap", "TabDiff's weakest"]]} value={sort} onChange={setSort} />
        <div className="collist">
          <div className="colrow colhead"><span>Column</span>{MODELS.map(m => <span key={m} className="sc">{m}</span>)}</div>
          {cols.map(c => {
            const s = D.cols[c].score, b = best(c);
            return (
              <button key={c} className={`colrow${c === col ? " sel" : ""}`} title={c} onClick={() => setCol(c)}>
                <span className="nm"><i className="sw" style={{ background: D.cols[c].type === "num" ? "var(--s1)" : "var(--s2)", width: 6, marginRight: 6 }} />{c}</span>
                {MODELS.map(m => <span key={m} className="sc" style={m === b ? { color: "var(--accent)", fontWeight: 600 } : undefined}>{f(s[m], 3)}</span>)}
              </button>
            );
          })}
        </div>
      </div>
      <div className="panel" style={{ alignContent: "start" }}>
        <div>
          <h3>{col}</h3>
          <p className="note">{C.type === "num" ? "Numeric · shown as share of rows per bin" : `Categorical · ${C.card} categories in real data${C.card > 12 ? " (top 12 shown, rest pooled as other)" : ""}`}</p>
        </div>
        {chart || <p className="note">Tick at least one source below.</p>}
        <div className="row">
          {["Real", ...MODELS].map(m => (
            <label key={m} className="chk"><input type="checkbox" checked={shown[m]} onChange={e => setShown(s => ({ ...s, [m]: e.target.checked }))} /><Sw color={MCOL[m]} />{m === "Real" ? "Real (train split)" : m}</label>
          ))}
        </div>
        <details className="more">
          <summary>Numbers</summary>
          <div className="tscroll" style={{ marginTop: 10 }}>
            <table>
              <thead><tr><th>Source</th>{C.type === "num" && <><th>Mean</th><th>Std</th></>}<th>Column score</th></tr></thead>
              <tbody>{["Real", ...MODELS].map(m => (
                <tr key={m}><td><Sw color={MCOL[m]} /> {m}</td>{C.type === "num" && <><td className="mono">{C.stats[m][0]}</td><td className="mono">{C.stats[m][1]}</td></>}<td className="mono">{m === "Real" ? "reference" : f(C.score[m], 4)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </details>
      </div>
    </div>
  );
}

const short = c => c.replace("number_", "n_").replace("num_", "n_");
const maeOf = (D, mn) => { const R = D.corr.Real, M = D.corr[mn]; let a = 0, c = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < R.length; j++) if (i !== j) { a += Math.abs(M[i][j] - R[i][j]); c++; } return a / c; };

function Correlations({ D }) {
  const [model, setModel] = useState("TabDiff");
  const [mode, setMode] = useState("diff");
  const R = D.corr.Real, M = D.corr[model], NUM = D.num, n = NUM.length;
  const W = 640, H = 560, m = { l: 150, t: 10, r: 10, b: 140 }, cs = (W - m.l - m.r) / n, ch = (H - m.t - m.b) / n;
  const lim = mode === "diff" ? 0.25 : 1;
  // diverging fill: blue below 0, red above, grey at 0 (mixed in CSS so it follows the theme)
  const fill = v => { const p = Math.max(-1, Math.min(1, v / lim)); return `color-mix(in srgb, ${p < 0 ? "var(--div-neg)" : "var(--div-pos)"} ${Math.round(Math.abs(p) * 100)}%, var(--div-mid))`; };
  const cells = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const v = mode === "diff" ? M[i][j] - R[i][j] : M[i][j];
    cells.push(
      <g key={i + "-" + j}>
        <rect x={m.l + j * cs + 1} y={m.t + i * ch + 1} width={cs - 2} height={ch - 2} rx={3} style={{ fill: fill(v) }}
          onPointerMove={e => tip.show(e, <><b>{NUM[i]} × {NUM[j]}</b><br />real {f(R[i][j], 3)}<br />{model} {f(M[i][j], 3)}<br />difference {f(M[i][j] - R[i][j], 3)}</>)}
          onPointerLeave={tip.hide} />
        {Math.abs(v) >= (mode === "diff" ? 0.1 : 0.3) && <text x={m.l + j * cs + cs / 2} y={m.t + i * ch + ch / 2 + 4} textAnchor="middle" style={{ fill: "var(--ink)", fontSize: 10, pointerEvents: "none" }}>{v.toFixed(2)}</text>}
      </g>
    );
  }
  return (
    <details className="more panel">
      <summary>Correlations between columns</summary>
      <div style={{ display: "grid", gap: 12, marginTop: 12 }}>
        <div className="row">
          <Seg label="Source" options={["Real", ...MODELS].map(x => [x, x])} value={model} onChange={setModel} />
          <Seg label="Show" options={[["raw", "Correlation"], ["diff", "Error vs real"]]} value={mode} onChange={setMode} />
        </div>
        <div className="grid2" style={{ alignItems: "center" }}>
          <div className="chart">
            <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Correlation heatmap">
              {cells}
              {NUM.map((c, i) => {
                const tx = m.l + i * cs + cs / 2, ty = H - m.b + 12;
                return <g key={c}><text x={m.l - 8} y={m.t + i * ch + ch / 2 + 4} textAnchor="end">{short(c)}</text><text x={tx} y={ty} textAnchor="end" transform={`rotate(-45 ${tx} ${ty})`}>{short(c)}</text></g>;
              })}
            </svg>
          </div>
          <div style={{ display: "grid", gap: 8 }}>
            <div className="tbig" style={{ fontSize: 34 }}>{f(maeOf(D, model), 3)}</div>
            <p className="note">Mean absolute difference between {model}'s numeric correlations and the real ones (off-diagonal). TabDiff {f(maeOf(D, "TabDiff"), 3)}, CTGAN {f(maeOf(D, "CTGAN"), 3)}, TVAE {f(maeOf(D, "TVAE"), 3)}.</p>
          </div>
        </div>
      </div>
    </details>
  );
}

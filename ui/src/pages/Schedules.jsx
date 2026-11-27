// Results › Noise schedules: the ablation of learned per-column vs one shared schedule.
import { useState } from "react";
import { useResults } from "../lib/data.js";
import { f } from "../lib/format.js";
import { LineChart } from "../components/Charts.jsx";
import { Sw } from "../components/Tooltip.jsx";
import Seg from "../components/Seg.jsx";
import { Loading, SubNav } from "../App.jsx";

const ARMS = [["per-column (learned)", "var(--s1)", "learned per column"], ["shared (fixed)", "var(--s2)", "shared schedule"]];

export default function Schedules() {
  const { data: D, error } = useResults();
  const [metric, setMetric] = useState("c2st_auc");
  return (
    <section className="view">
      <SubNav view="ablation" />
      <div className="hero">
        <h2>A simpler noise schedule worked better</h2>
        <p className="lede">The TabDiff paper learns a separate noise schedule for each column. When we tried it, one shared schedule gave more realistic patients at every step count.</p>
      </div>
      {!D ? <Loading error={error} /> : (() => {
        const p = D.abl.find(r => r.arm === ARMS[0][0] && r.steps === 50), s = D.abl.find(r => r.arm === ARMS[1][0] && r.steps === 50);
        const G = D.abl.filter(r => r.arm.includes("gamma"));
        return (
          <div className="panel">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <div className="legend">{ARMS.slice().reverse().map(([, c, n]) => <span key={n}><Sw color={c} />{n}</span>)}</div>
              <Seg label="Metric" options={[["shape", "Shape"], ["trend_err", "Trend error"], ["c2st_auc", "Spot-the-fake AUC"]]} value={metric} onChange={setMetric} />
            </div>
            <div style={{ maxWidth: 760, width: "100%", marginInline: "auto" }}>
              <LineChart series={ARMS.map(([a, c]) => ({ name: a, color: c, pts: D.abl.filter(r => r.arm === a).map(r => [r.steps, r[metric]]) }))}
                xlog xTicks={[10, 25, 50, 100]} xLabel="sampling steps" markers h={280} refs={metric === "c2st_auc" ? [{ y: 0.5, label: "ideal 0.5" }] : []}
                tFmt={v => f(v, 4)} xTipFmt={v => v + " steps"} label="Ablation by sampling steps" />
            </div>
            <p className="note">At 50 steps (used for the main results): shared {f(s.c2st_auc)} vs learned {f(p.c2st_auc)}. Closer to 0.5 is better.</p>
            <details className="more">
              <summary>Sampler churn γ and why the learned schedule lost</summary>
              <div style={{ display: "grid", gap: 12, marginTop: 12 }}>
                <div className="tscroll">
                  <table>
                    <thead><tr><th>γ</th><th>Shape ↑</th><th>Trend error ↓</th><th>C2ST → 0.5</th></tr></thead>
                    <tbody>{G.map(r => <tr key={r.gamma}><td className="mono">{r.gamma}{r.gamma === 0.1 ? " (selected)" : ""}</td><td className="mono">{f(r.shape, 4)}</td><td className="mono">{f(r.trend_err, 4)}</td><td className="mono">{f(r.c2st_auc, 4)}</td></tr>)}</tbody>
                  </table>
                </div>
                <p className="note">Most learned values hit the edge of their allowed range (7 of 9 numeric ρ ≈ 20, the cap). We think the training signal pushes the schedules to extremes instead of to a useful setting.</p>
              </div>
            </details>
          </div>
        );
      })()}
    </section>
  );
}

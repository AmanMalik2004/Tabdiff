// Real or fake? Guess whether a record is a real patient or one made by the chosen generator.
import { useEffect, useRef, useState } from "react";
import { useResults } from "../lib/data.js";
import { summarize } from "../lib/results.js";
import { f, lbl, MODELS, show } from "../lib/format.js";
import Seg from "../components/Seg.jsx";
import { Loading } from "../App.jsx";

const KEY = ["age", "gender", "race", "time_in_hospital", "num_lab_procedures", "num_medications", "number_inpatient", "number_emergency", "number_diagnoses", "diag_1", "diag_2", "A1Cresult", "insulin", "metformin", "change", "diabetesMed", "readmitted"];

export default function Game() {
  const { data: D, error } = useResults();
  return (
    <section className="view">
      <div className="hero">
        <h2>Real patient or fake?</h2>
        <p className="lede">Each card is a real patient or one made by the generator you pick. Can you beat 50%?</p>
      </div>
      {D ? <Play D={D} /> : <Loading error={error} />}
    </section>
  );
}

function Play({ D }) {
  const { ROWS, ALL } = summarize(D);
  const [opp, setOpp] = useState("TabDiff");
  const [score, setScore] = useState({ TabDiff: [0, 0], CTGAN: [0, 0], TVAE: [0, 0] });
  const draw = src => { const real = Math.random() < 0.5, S = D.samples[real ? "Real" : src]; return { real, row: S[Math.floor(Math.random() * S.length)] }; };
  const [card, setCard] = useState(() => draw("TabDiff"));
  const [answer, setAnswer] = useState(null); // null | true (correct) | false
  const [browse, setBrowse] = useState("Real");
  const nextRef = useRef(null);
  useEffect(() => { if (answer !== null) nextRef.current?.focus(); }, [answer]);

  const next = (src = opp) => { setCard(draw(src)); setAnswer(null); };
  const guess = saysReal => {
    if (answer !== null) return;
    const ok = saysReal === card.real;
    setAnswer(ok);
    setScore(s => ({ ...s, [opp]: [s[opp][0] + (ok ? 1 : 0), s[opp][1] + 1] }));
  };
  const cell = c => <div key={c}><div className="k">{lbl(c)}</div><div className="v">{show(c, card.row[ALL.indexOf(c)])}</div></div>;
  const s = score[opp], c2 = { TabDiff: ROWS.TabDiff.c2st_auc, CTGAN: ROWS.CTGAN.c2st_auc, TVAE: ROWS.TVAE.c2st_auc };

  return (
    <>
      <div className="game">
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <Seg label="Opponent" options={MODELS.map(m => [m, m])} value={opp} onChange={v => { setOpp(v); next(v); }} />
            <span className="mono note">record #{s[1] + (answer === null ? 1 : 0)}</span>
          </div>
          <div className="patient">{KEY.map(cell)}</div>
          <details className="more"><summary>All 37 columns</summary><div className="patient" style={{ marginTop: 10 }}>{ALL.map(cell)}</div></details>
          <div className="row">
            <button className="btn primary" disabled={answer !== null} onClick={() => guess(true)}>Real</button>
            <button className="btn primary" disabled={answer !== null} onClick={() => guess(false)}>Fake</button>
            {answer !== null && <button className="btn" ref={nextRef} onClick={() => next()}>Next →</button>}
          </div>
          <div className="result" role="status">
            {answer !== null && <><span style={{ color: `var(--${answer ? "good" : "bad"})` }}>{answer ? "✓ Correct" : "✗ Wrong"}</span> · this was {card.real ? "a real patient" : "made by " + opp}</>}
          </div>
        </div>
        <div className="panel" style={{ alignContent: "start" }}>
          <div className="eyebrow">Your score</div>
          <div className="tbig">{s[0]} / {s[1]}</div>
          <p className="note">{s[1] ? `${(s[0] / s[1] * 100).toFixed(0)}% against ${opp}. Chance is 50%.` : "Make a guess to start."}</p>
          <div className="tscroll">
            <table>
              <thead><tr><th>Opponent</th><th>You</th><th>C2ST AUC</th></tr></thead>
              <tbody>{MODELS.map(m => <tr key={m}><td>{m}</td><td className="mono">{score[m][1] ? `${(score[m][0] / score[m][1] * 100).toFixed(0)}% (${score[m][1]})` : "–"}</td><td className="mono">{f(c2[m], 3)}</td></tr>)}</tbody>
            </table>
          </div>
        </div>
      </div>
      <details className="more panel">
        <summary>Browse sample rows</summary>
        <div style={{ display: "grid", gap: 10, marginTop: 12 }}>
          <Seg label="Source" options={["Real", ...MODELS].map(x => [x, x])} value={browse} onChange={setBrowse} />
          <div className="tscroll" style={{ maxHeight: 420 }}>
            <table>
              <thead><tr>{ALL.map(c => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{D.samples[browse].map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className="mono">{show(ALL[j], v)}</td>)}</tr>)}</tbody>
            </table>
          </div>
        </div>
      </details>
    </>
  );
}

// Derived views of results.json shared by Home, Results and the game.
import { MODELS } from "./format.js";

export function summarize(D) {
  const agg = {};
  D.mainAgg.forEach(r => { agg[r.model.trim()] = r; });
  const TD = agg["TabDiff (ours), mean of 3 seed(s)"], SD = agg["std over seeds"], REAL = agg["Real train (utility upper bound)"];
  const ROWS = { TabDiff: TD, CTGAN: agg.CTGAN, TVAE: agg.TVAE };
  return { TD, SD, REAL, ROWS, ALL: D.num.concat(D.cat) };
}

export function metricList(REAL) {
  return [
    { k: "shape", n: "Column shape", dir: "hi", g: "Fidelity", d: "Average per-column similarity of marginals (1 − KS for numeric, 1 − TV for categorical). 1 is perfect." },
    { k: "trend_err", n: "Trend error", dir: "lo", g: "Fidelity", d: "1 − average similarity of pairwise column dependence (correlations and contingency tables). 0 is perfect." },
    { k: "c2st_auc", n: "C2ST AUC", dir: "half", g: "Fidelity", d: "A gradient-boosting classifier tries to tell real rows from synthetic ones. 0.5 means it cannot; 1.0 means trivially separable." },
    { k: "alpha_precision", n: "α-precision", dir: "hi", g: "Fidelity", d: "Do synthetic rows fall inside the dense regions of real data? Our Deep-SVDD approximation of Alaa et al. (2022)." },
    { k: "beta_recall", n: "β-recall", dir: "hi", g: "Fidelity", d: "Does the synthetic data cover the full variety of real data? Low values mean mode collapse." },
    { k: "util_auc", n: "Utility AUC", dir: "hi", g: "Utility", d: "We train a readmission classifier on synthetic data and test it on held-out real patients. Trained on real data, it scores 0.700.", ref: REAL.util_auc },
    { k: "util_acc", n: "Utility accuracy", dir: "hi", g: "Utility", d: "Accuracy of the same classifier at threshold 0.5. Trained on real data, it scores 0.646.", ref: REAL.util_acc },
    { k: "dcr_share", n: "DCR share", dir: "half", g: "Privacy", d: "Share of synthetic rows closer to a training row than to a held-out row (Gower distance). Above 0.5 would suggest copying." },
    { k: "dcr_mia_auc", n: "DCR attack AUC", dir: "half", g: "Privacy", d: "An attacker scores each patient by distance to the nearest synthetic row. At 0.5 they learn nothing." },
    { k: "dp_gap_gender", n: "Parity gap, gender", dir: "none", g: "Fairness", d: "Difference in positive-prediction rate between women and men for the downstream classifier. Real data gives 0.038; matching it is the goal, lower is not automatically better.", ref: REAL.dp_gap_gender },
    { k: "dp_gap_race", n: "Parity gap, race", dir: "none", g: "Fairness", d: "Largest gap in positive-prediction rate across race groups (n ≥ 100). Real data gives 0.251. CTGAN's tiny gap comes from a classifier that barely predicts positives.", ref: REAL.dp_gap_race },
  ];
}

export function bestOf(ROWS, mt) {
  const v = MODELS.map(m => ROWS[m][mt.k]);
  if (mt.dir === "hi") return MODELS[v.indexOf(Math.max(...v))];
  if (mt.dir === "lo") return MODELS[v.indexOf(Math.min(...v))];
  if (mt.dir === "half") { const d = v.map(x => Math.abs(x - 0.5)); return MODELS[d.indexOf(Math.min(...d))]; }
  return null;
}
export const dirTxt = { hi: "↑", lo: "↓", half: "→ 0.5", none: "≈ real" };

export const OMEGAS = [0, 0.3, 0.6, 1, 2, 4];
/** Leakage rows per guidance weight, averaged over seeds ("mean") or for one seed. */
export function leakRows(D, seed) {
  return OMEGAS.map(w => {
    const rs = D.leak.filter(r => r.omega === w && (seed === "mean" || r.seed === +seed));
    const avg = k => rs.reduce((a, r) => a + r[k], 0) / rs.length;
    return { w, am: avg("auc_member"), an: avg("auc_nonmember"), gap: avg("gap"), glo: avg("gap_lo"), ghi: avg("gap_hi"), mia: avg("mia_auc"), mlo: avg("mia_lo"), mhi: avg("mia_hi") };
  });
}

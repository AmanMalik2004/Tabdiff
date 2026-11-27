// A patient record drawn as a grid of cells. Numeric values blur with their noise level;
// hidden (masked) categories show as hatched blocks.
import { codeLabel, lbl, show } from "../lib/format.js";

const LMIN = Math.log(0.002), LMAX = Math.log(80);
/** Opacity and blur for a numeric value at noise level sigma. */
export function fog(sigma) {
  const lv = Math.min(1, Math.max(0, (Math.log(Math.max(sigma, 1e-6)) - LMIN) / (LMAX - LMIN)));
  return { op: Math.max(0.4, 1 - lv), blur: Math.max(0, lv * 4 - 0.4) };
}

/**
 * meta: column metadata; nums: 9 decoded numbers; sigs: 9 noise levels;
 * cats: 28 values or null when hidden; prevCats: previous step's cats (to flash newly revealed ones)
 */
export default function Cells({ meta, nums, sigs, cats, prevCats }) {
  return (
    <div className="cells">
      {meta.num.map((c, j) => {
        const g = fog(sigs[j]);
        return (
          <div className="cell num" key={c}>
            <div className="k">{lbl(c)}</div>
            <div className="v" style={{ opacity: g.op.toFixed(2), filter: `blur(${g.blur.toFixed(2)}px)` }}>{show(c, nums[j])}</div>
          </div>
        );
      })}
      {meta.cat.map((c, j) => {
        const v = cats[j], hidden = v === null, fresh = prevCats && !hidden && prevCats[j] === null;
        const txt = hidden ? "hidden" : (codeLabel(c, v) || show(c, v));
        return (
          <div key={c} className={`cell cat${hidden ? " masked" : ""}${fresh ? " fresh" : ""}${c === "readmitted" ? " target" : ""}`}>
            <div className="k">{lbl(c)}</div>
            <div className="v" title={txt}>{txt}</div>
          </div>
        );
      })}
    </div>
  );
}

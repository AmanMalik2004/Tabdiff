// Small SVG charts drawn to scale with theme tokens, with hover tooltips.
import { Fragment, useRef, useState } from "react";
import { tip, Sw } from "./Tooltip.jsx";
import { f } from "../lib/format.js";

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const t = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) t.push(+v.toFixed(10));
  return t;
}
const TipRows = ({ title, rows }) => (
  <>
    <b>{title}</b>
    {rows.map((r, i) => <Fragment key={i}><br /><Sw color={r.color} /> {r.name}: {r.value}</Fragment>)}
  </>
);

/**
 * Line chart. series: [{name, color, pts: [[x, y]], band?: [[x, lo, hi]], w?, dash?, op?}]
 * Options: h, xDomain, yDomain, xlog, ylog, xTicks, yTicks, xFmt, yFmt, tFmt, xTipFmt, xLabel, refs [{y,label}], markers, vline, hover
 */
export function LineChart({ series, h = 260, xDomain, yDomain, xlog, ylog, xTicks, yTicks, xFmt = v => v, yFmt = v => +v.toFixed(3), tFmt = v => f(v, 4), xTipFmt, xLabel, refs = [], markers, vline, hover = true, label }) {
  const W = 640, H = h, m = { l: 52, r: 16, t: 14, b: 34 };
  const svgRef = useRef(null);
  const [cross, setCross] = useState(null);
  const xs = series.flatMap(s => s.pts.map(p => p[0]));
  const ys = series.flatMap(s => s.pts.map(p => p[1])).concat(series.flatMap(s => (s.band || []).flatMap(b => [b[1], b[2]]))).concat(refs.map(r => r.y));
  let [x0, x1] = xDomain || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!yDomain) { const pad = (y1 - y0) * 0.1 || 0.01; y0 -= pad; y1 += pad; }
  const X = v => m.l + ((xlog ? Math.log(v) - Math.log(x0) : v - x0) / ((xlog ? Math.log(x1) - Math.log(x0) : x1 - x0) || 1)) * (W - m.l - m.r);
  const Y = v => H - m.b - ((ylog ? Math.log10(v) - Math.log10(y0) : v - y0) / ((ylog ? Math.log10(y1) - Math.log10(y0) : y1 - y0) || 1)) * (H - m.t - m.b);
  const yt = yTicks || (ylog ? (() => { const t = []; for (let e = Math.ceil(Math.log10(y0)); e <= Math.floor(Math.log10(y1)); e++) t.push(Math.pow(10, e)); return t; })() : niceTicks(y0, y1, 5));
  const xt = xTicks || niceTicks(x0, x1, 6);
  const xsU = [...new Set(xs)].sort((a, b) => a - b);

  const onMove = e => {
    const r = svgRef.current.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    let best = xsU[0], bd = 1e9;
    xsU.forEach(x => { const d = Math.abs(X(x) - px); if (d < bd) { bd = d; best = x; } });
    setCross(best);
    const rows = series.filter(s => !s.noTip).map(s => { const p = s.pts.find(q => q[0] === best); return p ? { color: s.color, name: s.name, value: tFmt(p[1]) } : null; }).filter(Boolean);
    tip.show(e, <TipRows title={(xTipFmt || xFmt)(best)} rows={rows} />);
  };
  const onLeave = () => { setCross(null); tip.hide(); };

  return (
    <div className="chart">
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {yt.map(v => (
          <g key={"y" + v}>
            <line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} style={{ stroke: "var(--line)" }} />
            <text x={m.l - 8} y={Y(v) + 4} textAnchor="end">{yFmt(v)}</text>
          </g>
        ))}
        {xt.map(v => <text key={"x" + v} x={X(v)} y={H - m.b + 18} textAnchor="middle">{xFmt(v)}</text>)}
        <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} style={{ stroke: "var(--muted)" }} />
        {xLabel && <text x={W - m.r} y={H - 4} textAnchor="end">{xLabel}</text>}
        {refs.map(r => (
          <g key={"r" + r.y}>
            <line x1={m.l} x2={W - m.r} y1={Y(r.y)} y2={Y(r.y)} style={{ stroke: "var(--muted)", strokeDasharray: "4 4" }} />
            {r.label && <text x={W - m.r} y={Y(r.y) - 5} textAnchor="end">{r.label}</text>}
          </g>
        ))}
        {series.map(s => (
          <g key={s.name}>
            {s.band && <polygon points={s.band.map(b => `${X(b[0])},${Y(b[2])}`).concat(s.band.slice().reverse().map(b => `${X(b[0])},${Y(b[1])}`)).join(" ")} style={{ fill: s.color, opacity: 0.16 }} />}
            <polyline points={s.pts.map(p => `${X(p[0])},${Y(p[1])}`).join(" ")}
              style={{ fill: "none", stroke: s.color, strokeWidth: s.w || 2, strokeLinejoin: "round", strokeLinecap: "round", strokeDasharray: s.dash ? "5 4" : undefined, opacity: s.op }} />
            {markers && s.pts.map(p => <circle key={p[0]} cx={X(p[0])} cy={Y(p[1])} r={4} style={{ fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }} />)}
          </g>
        ))}
        {vline != null && <line x1={X(vline)} x2={X(vline)} y1={m.t} y2={H - m.b} style={{ stroke: "var(--accent)", strokeWidth: 1.5 }} />}
        {cross != null && <line x1={X(cross)} x2={X(cross)} y1={m.t} y2={H - m.b} style={{ stroke: "var(--muted)" }} />}
        {hover && <rect x={m.l} y={m.t} width={W - m.l - m.r} height={H - m.t - m.b} style={{ fill: "transparent" }} onPointerMove={onMove} onPointerLeave={onLeave} />}
      </svg>
    </div>
  );
}

/**
 * Grouped bar chart. cats: labels; series: [{name, color, vals, err?, colors?}]
 * Options: h, yMin, yMax, yFmt, tFmt, refs, rot, hideX, tipCat
 */
export function BarChart({ cats, series, h = 280, yMin, yMax, yFmt = v => +v.toFixed(3), tFmt = v => f(v, 4), refs = [], rot, hideX, tipCat, label }) {
  const W = 640, H = h, m = { l: 48, r: 12, t: 12, b: rot ? 78 : 34 };
  const [hot, setHot] = useState(-1);
  const allv = series.flatMap(s => s.vals).concat(refs.map(r => r.y));
  const y0 = yMin != null ? yMin : 0, y1 = yMax != null ? yMax : Math.max(...allv) * 1.08;
  const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const n = cats.length, gw = (W - m.l - m.r) / n, ns = series.length, gap = 2;
  const bw = Math.max(2, Math.min(28, (gw * 0.82 - gap * (ns - 1)) / ns));
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {niceTicks(y0, y1, 5).map(v => (
          <g key={"y" + v}>
            <line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} style={{ stroke: "var(--line)" }} />
            <text x={m.l - 8} y={Y(v) + 4} textAnchor="end">{yFmt(v)}</text>
          </g>
        ))}
        {cats.map((c, i) => {
          const gx = m.l + i * gw + (gw - (bw * ns + gap * (ns - 1))) / 2;
          const tx = m.l + i * gw + gw / 2, ty = H - m.b + 16;
          const text = String(c).length > 14 ? String(c).slice(0, 13) + "…" : c;
          return (
            <g key={i}>
              {hot === i && <rect x={m.l + i * gw} y={m.t} width={gw} height={H - m.t - m.b} style={{ fill: "var(--sunk)", opacity: 0.5 }} />}
              {series.map((s, j) => {
                const v = s.vals[i]; if (v == null) return null;
                const x = gx + j * (bw + gap), y = Y(Math.max(v, y0)), hh = Math.max(0, Y(y0) - y), rr = Math.min(4, bw / 2, hh);
                const d = `M${x},${Y(y0)} L${x},${y + rr} Q${x},${y} ${x + rr},${y} L${x + bw - rr},${y} Q${x + bw},${y} ${x + bw},${y + rr} L${x + bw},${Y(y0)} Z`;
                const e = s.err && s.err[i];
                return (
                  <g key={s.name}>
                    <path d={d} style={{ fill: (s.colors && s.colors[i]) || s.color }} />
                    {e ? <line x1={x + bw / 2} x2={x + bw / 2} y1={Y(v - e)} y2={Y(v + e)} style={{ stroke: "var(--ink)", strokeWidth: 1.5 }} /> : null}
                  </g>
                );
              })}
              {(!hideX || i % Math.ceil(n / 12) === 0) && (rot
                ? <text x={tx} y={ty - 4} textAnchor="end" transform={`rotate(-40 ${tx} ${ty - 4})`}>{text}</text>
                : <text x={tx} y={ty} textAnchor="middle">{text}</text>)}
              <rect x={m.l + i * gw} y={m.t} width={gw} height={H - m.t - m.b} style={{ fill: "transparent" }}
                onPointerMove={e => { setHot(i); tip.show(e, <TipRows title={tipCat ? tipCat(i) : c} rows={series.map(s => ({ color: (s.colors && s.colors[i]) || s.color, name: s.name, value: tFmt(s.vals[i]) }))} />); }}
                onPointerLeave={() => { setHot(-1); tip.hide(); }} />
            </g>
          );
        })}
        <line x1={m.l} x2={W - m.r} y1={Y(y0)} y2={Y(y0)} style={{ stroke: "var(--muted)" }} />
        {refs.map(r => (
          <g key={"r" + r.y}>
            <line x1={m.l} x2={W - m.r} y1={Y(r.y)} y2={Y(r.y)} style={{ stroke: "var(--ink)", strokeDasharray: "4 4" }} />
            {r.label && <text x={W - m.r} y={Y(r.y) - 5} textAnchor="end" style={{ fill: "var(--ink)" }}>{r.label}</text>}
          </g>
        ))}
      </svg>
    </div>
  );
}

/* TabDiff inference engine: a plain-JavaScript port of the trained denoiser, sampler and CFG imputer in tabdiff.py. */
(function (root) {
  "use strict";
  const TMIN = 1e-3;

  // ---------- weights ----------
  function halfToFloat(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  function decodeB64(b64) {
    if (typeof atob === "function") { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  function loadModel(json) {
    const bytes = decodeB64(json.b64), u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const lut = new Float32Array(65536); for (let i = 0; i < 65536; i++) lut[i] = halfToFloat(i);
    const W = {};
    for (const k in json.tensors) {
      const [off, shape] = json.tensors[k]; const n = shape.reduce((a, b) => a * b, 1);
      const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = lut[u16[off + i]];
      W[k] = a;
    }
    const c = json.cfg;
    return { W, d: c.d, L: c.layers, H: c.heads, nNum: c.n_num, cards: c.cards, rho: json.sched.rho, k: json.sched.k, smin: json.sched.smin, smax: json.sched.smax };
  }

  // ---------- math ----------
  function linear(x, M, inD, w, b, outD) { // x [M,inD], w [outD,inD]; 2 rows x 4 outputs register-blocked
    const y = new Float32Array(M * outD), o4 = outD - (outD % 4);
    for (let m = 0; m < M; m += 2) {
      const two = m + 1 < M, xo = m * inD, xo2 = two ? xo + inD : xo;
      for (let o = 0; o < o4; o += 4) {
        const w0 = o * inD, w1 = w0 + inD, w2 = w1 + inD, w3 = w2 + inD;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (let i = 0; i < inD; i++) {
          const xv = x[xo + i], xv2 = x[xo2 + i], q0 = w[w0 + i], q1 = w[w1 + i], q2 = w[w2 + i], q3 = w[w3 + i];
          a0 += xv * q0; a1 += xv * q1; a2 += xv * q2; a3 += xv * q3; c0 += xv2 * q0; c1 += xv2 * q1; c2 += xv2 * q2; c3 += xv2 * q3;
        }
        const b0 = b ? b[o] : 0, b1 = b ? b[o + 1] : 0, b2 = b ? b[o + 2] : 0, b3 = b ? b[o + 3] : 0, yo = m * outD + o;
        y[yo] = a0 + b0; y[yo + 1] = a1 + b1; y[yo + 2] = a2 + b2; y[yo + 3] = a3 + b3;
        if (two) { const y2 = yo + outD; y[y2] = c0 + b0; y[y2 + 1] = c1 + b1; y[y2 + 2] = c2 + b2; y[y2 + 3] = c3 + b3; }
      }
      for (let r = m; r < (two ? m + 2 : m + 1); r++) for (let o = o4; o < outD; o++) {
        let s = b ? b[o] : 0; const wo = o * inD, xr = r * inD; for (let i = 0; i < inD; i++) s += x[xr + i] * w[wo + i]; y[r * outD + o] = s;
      }
    }
    return y;
  }
  function erf(x) { // Abramowitz-Stegun 7.1.26
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
  const silu = x => x / (1 + Math.exp(-x));
  function layerNorm(x, M, d, g, b) {
    const y = new Float32Array(M * d);
    for (let m = 0; m < M; m++) {
      const o = m * d; let mu = 0; for (let i = 0; i < d; i++) mu += x[o + i]; mu /= d;
      let v = 0; for (let i = 0; i < d; i++) { const z = x[o + i] - mu; v += z * z; } v /= d;
      const r = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < d; i++) y[o + i] = (x[o + i] - mu) * r * (g ? g[i] : 1) + (b ? b[i] : 0);
    }
    return y;
  }
  function randn() { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ---------- schedules ----------
  function sigma(m, t, j) { const r = m.rho[j], a = Math.pow(m.smin, 1 / r), b = Math.pow(m.smax, 1 / r); return Math.pow(a + t * (b - a), r); }
  function maskProb(m, t, j) { return Math.pow(t, m.k[j]); }

  // ---------- denoiser forward: xn [B,nNum] (already c_in-scaled), csig [B,nNum], xc [B,nCat] ints, t [B] ----------
  function net(m, xn, csig, xc, t, B) {
    const { W, d, L, H, nNum, cards } = m, nCat = cards.length, N = nNum + nCat, dh = d / H;
    const h = new Float32Array(B * N * d);
    for (let b = 0; b < B; b++) {
      for (let j = 0; j < nNum; j++) {
        const o = (b * N + j) * d, x = xn[b * nNum + j], cs = csig[b * nNum + j];
        for (let i = 0; i < d; i++) h[o + i] = x * W["net.num_w"][j * d + i] + W["net.num_b"][j * d + i] + cs * W["net.num_u"][j * d + i] + W["net.col_emb"][j * d + i];
      }
      for (let j = 0; j < nCat; j++) {
        const o = (b * N + nNum + j) * d, e = W[`net.emb.${j}.weight`], id = xc[b * nCat + j];
        for (let i = 0; i < d; i++) h[o + i] = e[id * d + i] + W["net.col_emb"][(nNum + j) * d + i];
      }
    }
    // time embedding -> t_mlp
    const half = d / 2, te = new Float32Array(B * d);
    for (let b = 0; b < B; b++) for (let i = 0; i < half; i++) {
      const f = Math.exp(-Math.log(10000) * i / half), a = 1000 * t[b] * f;
      te[b * d + i] = Math.sin(a); te[b * d + half + i] = Math.cos(a);
    }
    let c = linear(te, B, d, W["net.t_mlp.0.weight"], W["net.t_mlp.0.bias"], d);
    for (let i = 0; i < c.length; i++) c[i] = silu(c[i]);
    c = linear(c, B, d, W["net.t_mlp.2.weight"], W["net.t_mlp.2.bias"], d);
    const sc = new Float32Array(c.length); for (let i = 0; i < c.length; i++) sc[i] = silu(c[i]);
    const M = B * N;
    for (let l = 0; l < L; l++) {
      const p = `net.blocks.${l}.`;
      const ada = linear(sc, B, d, W[p + "ada.weight"], W[p + "ada.bias"], 6 * d); // [B, 6d]: s1 g1 a1 s2 g2 a2
      let hn = layerNorm(h, M, d);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) { const o = (b * N + n) * d, ao = b * 6 * d;
        for (let i = 0; i < d; i++) hn[o + i] = hn[o + i] * (1 + ada[ao + d + i]) + ada[ao + i]; }
      const qkv = linear(hn, M, d, W[p + "qkv.weight"], W[p + "qkv.bias"], 3 * d);
      const att = new Float32Array(M * d), sc2 = 1 / Math.sqrt(dh), row = new Float32Array(N);
      for (let b = 0; b < B; b++) for (let hd = 0; hd < H; hd++) for (let qi = 0; qi < N; qi++) {
        const qo = (b * N + qi) * 3 * d + hd * dh; let mx = -Infinity;
        for (let kj = 0; kj < N; kj++) { const ko = (b * N + kj) * 3 * d + d + hd * dh; let s = 0;
          for (let i = 0; i < dh; i++) s += qkv[qo + i] * qkv[ko + i]; s *= sc2; row[kj] = s; if (s > mx) mx = s; }
        let z = 0; for (let kj = 0; kj < N; kj++) { row[kj] = Math.exp(row[kj] - mx); z += row[kj]; }
        const oo = (b * N + qi) * d + hd * dh;
        for (let kj = 0; kj < N; kj++) { const w = row[kj] / z, vo = (b * N + kj) * 3 * d + 2 * d + hd * dh;
          for (let i = 0; i < dh; i++) att[oo + i] += w * qkv[vo + i]; }
      }
      const pr = linear(att, M, d, W[p + "proj.weight"], W[p + "proj.bias"], d);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) { const o = (b * N + n) * d, ao = b * 6 * d + 2 * d;
        for (let i = 0; i < d; i++) h[o + i] += ada[ao + i] * pr[o + i]; }
      hn = layerNorm(h, M, d);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) { const o = (b * N + n) * d, ao = b * 6 * d;
        for (let i = 0; i < d; i++) hn[o + i] = hn[o + i] * (1 + ada[ao + 4 * d + i]) + ada[ao + 3 * d + i]; }
      const m1 = linear(hn, M, d, W[p + "mlp.0.weight"], W[p + "mlp.0.bias"], 4 * d);
      for (let i = 0; i < m1.length; i++) m1[i] = gelu(m1[i]);
      const m2 = linear(m1, M, 4 * d, W[p + "mlp.2.weight"], W[p + "mlp.2.bias"], d);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) { const o = (b * N + n) * d, ao = b * 6 * d + 5 * d;
        for (let i = 0; i < d; i++) h[o + i] += ada[ao + i] * m2[o + i]; }
    }
    const hf = layerNorm(h, M, d, W["net.norm.weight"], W["net.norm.bias"]);
    const f = new Float32Array(B * nNum);
    for (let b = 0; b < B; b++) for (let j = 0; j < nNum; j++) { const o = (b * N + j) * d; let s = W["net.num_out_b"][j];
      for (let i = 0; i < d; i++) s += hf[o + i] * W["net.num_out"][j * d + i]; f[b * nNum + j] = s; }
    return { f, hf, N };
  }
  function headLogits(m, out, B, j) { // logits of categorical column j for each row -> array of Float32Array
    const { d, nNum, cards, W } = m, K = cards[j], res = [];
    for (let b = 0; b < B; b++) {
      const o = (b * out.N + nNum + j) * d, w = W[`net.heads.${j}.weight`], bb = W[`net.heads.${j}.bias`], lg = new Float32Array(K);
      for (let k = 0; k < K; k++) { let s = bb[k]; const wo = k * d; for (let i = 0; i < d; i++) s += out.hf[o + i] * w[wo + i]; lg[k] = s; }
      res.push(lg);
    }
    return res;
  }
  // EDM-preconditioned prediction. sig [B,nNum]
  function predict(m, xt, xc, t, sig, B) {
    const nNum = m.nNum, xin = new Float32Array(B * nNum), cs = new Float32Array(B * nNum);
    for (let i = 0; i < B * nNum; i++) { const s2 = sig[i] * sig[i] + 1; xin[i] = xt[i] / Math.sqrt(s2); cs[i] = Math.log(sig[i]) / 4; }
    const out = net(m, xin, cs, xc, t, B), D = new Float32Array(B * nNum);
    for (let i = 0; i < B * nNum; i++) { const s2 = sig[i] * sig[i] + 1; D[i] = xt[i] / s2 + sig[i] / Math.sqrt(s2) * out.f[i]; }
    return { D, out };
  }
  function softmaxSample(lg) { let mx = -Infinity; for (const v of lg) if (v > mx) mx = v; let z = 0; const p = lg.map(v => { const e = Math.exp(v - mx); z += e; return e; });
    let u = Math.random() * z; for (let k = 0; k < p.length; k++) { u -= p[k]; if (u <= 0) return k; } return p.length - 1; }
  function sigRow(m, t, B) { const s = new Float32Array(B * m.nNum); for (let b = 0; b < B; b++) for (let j = 0; j < m.nNum; j++) s[b * m.nNum + j] = sigma(m, t[b], j); return s; }

  // ---------- sampler as a generator: yields state after every step ----------
  function* sample(m, B, steps, gamma) {
    const nNum = m.nNum, nCat = m.cards.length;
    const ts = Array.from({ length: steps + 1 }, (_, i) => 1 - i * (1 - TMIN) / steps);
    let xn = new Float32Array(B * nNum); for (let b = 0; b < B; b++) for (let j = 0; j < nNum; j++) xn[b * nNum + j] = randn() * sigma(m, 1, j);
    const xc = new Int32Array(B * nCat); for (let b = 0; b < B; b++) for (let j = 0; j < nCat; j++) xc[b * nCat + j] = m.cards[j];
    let D = new Float32Array(B * nNum);
    yield { step: 0, steps, t: 1, xn, xc, D, sig: sigRow(m, new Array(B).fill(1), B) };
    for (let i = 0; i < steps; i++) {
      let tc = ts[i]; const s = ts[i + 1];
      if (gamma > 0 && i > 0) {
        const th = Math.min(tc * (1 + gamma), 1);
        for (let b = 0; b < B; b++) for (let j = 0; j < nNum; j++) { const add = Math.sqrt(Math.max(0, sigma(m, th, j) ** 2 - sigma(m, tc, j) ** 2)); xn[b * nNum + j] += add * randn(); }
        for (let b = 0; b < B; b++) for (let j = 0; j < nCat; j++) { const mt = maskProb(m, tc, j), mh = maskProb(m, th, j);
          const pre = Math.min(1, Math.max(0, (mh - mt) / Math.max(1 - mt, 1e-6)));
          if (xc[b * nCat + j] !== m.cards[j] && Math.random() < pre) xc[b * nCat + j] = m.cards[j]; }
        tc = th;
      }
      const tt = new Array(B).fill(tc), ss = new Array(B).fill(s);
      const sc = sigRow(m, tt, B), sn = sigRow(m, ss, B);
      const r1 = predict(m, xn, xc, tt, sc, B); D = r1.D;
      const d1 = new Float32Array(B * nNum), xnext = new Float32Array(B * nNum);
      for (let q = 0; q < B * nNum; q++) { d1[q] = (xn[q] - D[q]) / sc[q]; xnext[q] = xn[q] + (sn[q] - sc[q]) * d1[q]; }
      const r2 = predict(m, xnext, xc, ss, sn, B);
      for (let q = 0; q < B * nNum; q++) xnext[q] = xn[q] + (sn[q] - sc[q]) * 0.5 * (d1[q] + (xnext[q] - r2.D[q]) / sn[q]);
      xn = xnext;
      for (let j = 0; j < nCat; j++) {
        const mc = maskProb(m, tc, j), mn = maskProb(m, s, j);
        let pun = Math.min(1, Math.max(0, (mc - mn) / Math.max(mc, 1e-12))); if (i === steps - 1) pun = 1;
        let lgs = null;
        for (let b = 0; b < B; b++) if (xc[b * nCat + j] === m.cards[j] && Math.random() < pun) { lgs = lgs || headLogits(m, r1.out, B, j); xc[b * nCat + j] = softmaxSample(lgs[b]); }
      }
      if (i === steps - 1) { const tl = new Array(B).fill(ts[steps]); D = predict(m, xn, xc, tl, sigRow(m, tl, B), B).D; xn = D; }
      yield { step: i + 1, steps, t: s, xn, xc, D, sig: sn };
    }
  }

  // ---------- CFG imputation of categorical column ycol, K samples of one patient ----------
  function* impute(m, ym, xn0, xc0, ycol, K, steps, w) {
    const nNum = m.nNum, nCat = m.cards.length, Ky = m.cards[ycol];
    const ts = Array.from({ length: steps + 1 }, (_, i) => 1 - i * (1 - TMIN) / steps);
    const yc = new Int32Array(K).fill(Ky);
    const pTrace = [];
    yield { step: 0, steps, yc, p1: null };
    for (let i = 0; i < steps; i++) {
      const tc = ts[i], s = ts[i + 1], tt = new Array(K).fill(tc);
      const sg = sigRow(m, tt, K), xt = new Float32Array(K * nNum), xct = new Int32Array(K * nCat);
      for (let b = 0; b < K; b++) {
        for (let j = 0; j < nNum; j++) xt[b * nNum + j] = xn0[j] + sg[b * nNum + j] * randn();
        for (let j = 0; j < nCat; j++) xct[b * nCat + j] = Math.random() < maskProb(m, tc, j) ? m.cards[j] : xc0[j];
        xct[b * nCat + ycol] = yc[b];
      }
      const r = predict(m, xt, xct, tt, sg, K), lgs = headLogits(m, r.out, K, ycol);
      let lpU = null;
      if (w > 0 && ym) { const ry = net(ym, new Float32Array(0), new Float32Array(0), Int32Array.from(yc), tt, K); lpU = headLogits(ym, ry, K, 0); }
      const myT = maskProb(m, tc, ycol), myS = maskProb(m, s, ycol);
      let pun = Math.min(1, Math.max(0, (myT - myS) / Math.max(myT, 1e-12))); if (i === steps - 1) pun = 1;
      let pSum = 0;
      for (let b = 0; b < K; b++) {
        let lp = logSoftmax(lgs[b]);
        if (lpU) { const lu = logSoftmax(lpU[b]); lp = logSoftmax(lp.map((v, k) => (1 + w) * v - w * lu[k])); }
        const p1 = Math.exp(lp[1]); pSum += p1;
        if (yc[b] === Ky && Math.random() < pun) yc[b] = Math.random() < p1 ? 1 : 0;
      }
      pTrace.push(pSum / K);
      yield { step: i + 1, steps, yc, p1: pSum / K, pTrace };
    }
  }
  function logSoftmax(a) { let mx = -Infinity; for (const v of a) if (v > mx) mx = v; let z = 0; for (const v of a) z += Math.exp(v - mx); const l = Math.log(z) + mx; return Array.from(a, v => v - l); }

  // ---------- preprocessing ----------
  function ndtri(p) { // Acklam inverse normal CDF
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425; let q, r;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    q = p - 0.5; r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const ncdf = x => 0.5 * (1 + erf(x / Math.SQRT2));
  function interp(x, xp, fp) { const n = xp.length; if (x <= xp[0]) return fp[0]; if (x >= xp[n - 1]) return fp[n - 1];
    let lo = 0, hi = n - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
    const dx = xp[hi] - xp[lo]; return dx === 0 ? fp[lo] : fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / dx; }
  const BT = 1e-7;
  function qtForward(meta, j, x) { // sklearn QuantileTransformer(normal).transform for feature j
    const q = meta.quantiles[j], r = meta.references, n = q.length;
    let u;
    if (x <= q[0]) u = 0; else if (x >= q[n - 1]) u = 1;
    else { const nq = q.map(v => -v).reverse(), nr = r.map(v => -v).reverse(); u = 0.5 * (interp(x, q, r) - interp(-x, nq, nr)); }
    return ndtri(Math.min(Math.max(u, BT), 1 - BT));
  }
  function qtInverse(meta, j, z) {
    const q = meta.quantiles[j], r = meta.references;
    let u = ncdf(z); if (z <= ndtri(BT)) u = 0; if (z >= ndtri(1 - BT)) u = 1;
    return interp(u, r, q);
  }
  function decodeNum(meta, j, z) { return Math.min(meta.hi[j], Math.max(meta.lo[j], Math.round(qtInverse(meta, j, z)))); }

  // ---------- gradient-boosting classifiers ----------
  function gbmProb(g, x) { let s = g.base; for (const tr of g.trees) { let n = 0; for (;;) { const nd = tr[n]; if (nd[4]) { s += nd[5]; break; }
    const v = x[nd[0]]; n = (Number.isNaN(v) ? nd[6] : v <= nd[1]) ? nd[2] : nd[3]; } } return 1 / (1 + Math.exp(-s)); }
  function gbmContrib(g, x) { // per-feature contribution via path attribution (Saabas)
    const nF = x.length, c = new Float64Array(nF);
    for (const tr of g.trees) { const mean = nodeMean(tr); let n = 0;
      for (;;) { const nd = tr[n]; if (nd[4]) break; const v = x[nd[0]]; const nx = (Number.isNaN(v) ? nd[6] : v <= nd[1]) ? nd[2] : nd[3];
        c[nd[0]] += mean[nx] - mean[n]; n = nx; } }
    return c;
  }
  const meanCache = new WeakMap();
  function nodeMean(tr) { if (meanCache.has(tr)) return meanCache.get(tr); const m = new Float64Array(tr.length), cnt = new Float64Array(tr.length);
    const visit = n => { const nd = tr[n]; if (nd[4]) { m[n] = nd[5]; cnt[n] = nd[7] || 1; return; } visit(nd[2]); visit(nd[3]); cnt[n] = cnt[nd[2]] + cnt[nd[3]]; m[n] = (m[nd[2]] * cnt[nd[2]] + m[nd[3]] * cnt[nd[3]]) / cnt[n]; };
    visit(0); meanCache.set(tr, m); return m; }

  root.TabDiffEngine = { loadModel, sample, impute, predict, net, headLogits, sigma, maskProb, qtForward, qtInverse, decodeNum, gbmProb, gbmContrib };
})(typeof window !== "undefined" ? window : globalThis);

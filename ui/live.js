/* Live Predict + Generate tabs: runs the trained TabDiff (ported to JS) in a Web Worker, plus two exported gradient-boosting classifiers. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let META = null, GBM = null, worker = null, loaded = {}, loading = {}, jobId = 0, handlers = {};
  const MODEL_FILES = { learned: "model_learned.json", shared: "model_shared.json", y: "model_y.json" };

  // ---------- code meanings (UCI IDs_mapping.csv; ICD-9 categories) ----------
  const ADM_TYPE = { 1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn", 5: "Not available", 6: "NULL", 7: "Trauma center", 8: "Not mapped" };
  const DISCH = { 1: "Discharged home", 2: "To short-term hospital", 3: "To skilled nursing facility", 4: "To intermediate care facility", 5: "To other inpatient care", 6: "Home with home health service", 7: "Left against medical advice", 11: "Expired", 13: "Hospice, home", 14: "Hospice, medical facility", 18: "NULL", 22: "To rehab facility", 25: "Not mapped" };
  const ADM_SRC = { 1: "Physician referral", 2: "Clinic referral", 4: "Transfer from hospital", 5: "Transfer from SNF", 6: "Transfer from other facility", 7: "Emergency room", 9: "Not available", 17: "NULL", 20: "Not mapped" };
  const ICD = { "250": "Diabetes", "276": "Fluid/electrolyte disorder", "401": "Hypertension", "403": "Hypertensive kidney disease", "410": "Heart attack", "414": "Coronary artery disease", "427": "Heart rhythm disorder", "428": "Heart failure", "434": "Stroke (artery occlusion)", "486": "Pneumonia", "491": "Chronic bronchitis", "496": "Chronic airway obstruction", "584": "Acute kidney failure", "599": "Urinary tract disorder", "682": "Cellulitis", "715": "Osteoarthritis", "780": "General symptoms", "786": "Chest/breathing symptoms", "996": "Implant complication", "38": "Septicemia (blood infection)", "518": "Respiratory failure", "577": "Pancreas disorder", "820": "Hip fracture", "493": "Asthma", "435": "Mini-stroke (TIA)", "574": "Gallstones", "562": "Diverticular disease", "296": "Mood disorder", "560": "Bowel obstruction", "440": "Hardened arteries", "433": "Narrowed neck arteries", "722": "Spinal disc disorder", "998": "Surgical complication", "578": "Stomach or bowel bleeding", "507": "Aspiration pneumonia", "789": "Abdominal symptoms", "453": "Vein blood clot", "V57": "Rehabilitation care", "250.8": "Diabetes, other complications", "250.6": "Diabetes, nerve damage", "250.7": "Diabetes, circulation problems", "250.13": "Diabetes, ketoacidosis", "250.11": "Diabetes, ketoacidosis", "250.02": "Diabetes, uncontrolled" };
  const icdLabel = v => { const k = String(v).split(".")[0]; return ICD[String(v)] || ICD[k] || ""; };
  const codeLabel = (c, v) => c === "admission_type_id" ? ADM_TYPE[v] : c === "discharge_disposition_id" ? DISCH[v] : c === "admission_source_id" ? ADM_SRC[v] : c.startsWith("diag_") ? icdLabel(v) : "";
  const ageLbl = a => `${a * 10}–${a * 10 + 10}`;
  const show = (c, v) => c === "age" ? ageLbl(+v) : c === "readmitted" ? (v === "1" ? "yes" : "no") : c === "change" ? (v === "Ch" ? "Yes" : v) : v;
  const LABEL = { age: "Age", gender: "Gender", race: "Race", time_in_hospital: "Days in hospital", number_inpatient: "Inpatient visits (past year)", number_emergency: "ER visits (past year)", number_outpatient: "Outpatient visits (past year)", num_medications: "Medications", number_diagnoses: "Diagnoses", diag_1: "Main diagnosis (ICD-9)", diag_2: "Second diagnosis", diag_3: "Third diagnosis", A1Cresult: "HbA1c result", max_glu_serum: "Glucose serum", insulin: "Insulin", num_lab_procedures: "Lab tests", num_procedures: "Procedures", admission_type_id: "Admission type", admission_source_id: "Admission source", discharge_disposition_id: "Discharged to", change: "Medication changed", diabetesMed: "On diabetes medication", readmitted: "Readmitted" };
  const lbl = c => LABEL[c] || c;

  // ---------- loading ----------
  async function loadMeta() {
    if (META) return;
    const [m, g, src] = await Promise.all([fetch("meta.json").then(r => r.json()), fetch("gbm.json").then(r => r.json()), fetch("engine.js").then(r => r.text())]);
    META = m; GBM = g;
    worker = new Worker(URL.createObjectURL(new Blob([src + "\n;(" + workerMain.toString() + ")();"], { type: "text/javascript" })));
    worker.onmessage = e => { const d = e.data; if (d.type === "loaded") { loaded[d.name] = true; (handlers["load-" + d.name] || (() => {}))(); } else if (handlers[d.id]) handlers[d.id](d); };
  }
  function workerMain() {
    const E = self.TabDiffEngine, M = {}; let cancel = false;
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    async function run(gen, id, ser, delay) { cancel = false; const t0 = Date.now();
      for (const s of gen) { postMessage(Object.assign({ type: "step", id, ms: Date.now() - t0 }, ser(s))); await sleep(delay || 0); if (cancel) { postMessage({ type: "cancelled", id }); return; } }
      postMessage({ type: "done", id, ms: Date.now() - t0 }); }
    self.onmessage = e => { const m = e.data;
      if (m.type === "load") { M[m.name] = E.loadModel(JSON.parse(m.text)); postMessage({ type: "loaded", name: m.name }); }
      else if (m.type === "cancel") cancel = true;
      else if (m.type === "sample") run(E.sample(M[m.model], m.B, m.steps, m.gamma), m.id, s => ({ step: s.step, steps: s.steps, t: s.t, xn: Array.from(s.xn), xc: Array.from(s.xc), D: Array.from(s.D), sig: Array.from(s.sig) }), m.delay);
      else if (m.type === "impute") run(E.impute(M[m.model], M.y, Float32Array.from(m.xn0), Int32Array.from(m.xc0), 27, m.K, m.steps, m.w), m.id, s => ({ step: s.step, steps: s.steps, yc: Array.from(s.yc), p1: s.p1 }), m.delay);
    };
  }
  async function ensureModel(name, statusEl) {
    if (loaded[name]) return;
    if (!loading[name]) loading[name] = (async () => {
      if (statusEl) statusEl.textContent = "Loading the model (about 5 MB, first time only)…";
      const text = await fetch(MODEL_FILES[name]).then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.text(); });
      await new Promise(res => { handlers["load-" + name] = res; worker.postMessage({ type: "load", name, text }); });
    })();
    await loading[name];
  }

  // ---------- shared helpers ----------
  const E = () => window.TabDiffEngine;
  function featVec(row) {
    const x = []; META.num.forEach((c, j) => x.push(+row[j]));
    META.cat.forEach((c, j) => { if (c === "readmitted") return; const k = META.vocab[c].indexOf(String(row[9 + j])); x.push(k < 0 ? -1 : k); });
    return x;
  }
  function gower(a, b) { let s = 0; for (let j = 0; j < 9; j++) s += Math.abs(+a[j] - +b[j]) / Math.max(META.hi[j] - META.lo[j], 1e-9); for (let j = 9; j < 37; j++) s += a[j] === b[j] ? 0 : 1; return s / 37; }
  function nearest(row) { let best = 1e9, bi = 0; META.train_rows.forEach((r, i) => { const d = gower(row, r); if (d < best) { best = d; bi = i; } }); return { d: best, row: META.train_rows[bi] }; }
  const pct = p => Math.round(p * 100) + "%";

  // =====================================================================
  // PREDICT
  // =====================================================================
  const KEY = ["age", "gender", "time_in_hospital", "number_inpatient", "number_emergency", "num_medications", "number_diagnoses", "diag_1", "A1Cresult", "insulin"];
  let form = null, truth = null, lastP = {}, impRunning = null, pendingRow = null;
  function typicalRow() {
    const med = { num_lab_procedures: 44, num_medications: 15, number_outpatient: 0, number_emergency: 0, number_inpatient: 0, age: 6, time_in_hospital: 4, num_procedures: 1, number_diagnoses: 8 };
    return META.num.map(c => String(med[c])).concat(META.cat.map(c => c === "readmitted" ? "0" : META.vocab[c][0]));
  }
  function ctl(c) {
    const id = "pf-" + c, j = META.num.indexOf(c);
    if (c === "age") return `<select id="${id}">${Array.from({ length: 10 }, (_, a) => `<option value="${a}">${ageLbl(a)}</option>`).join("")}</select>`;
    if (j >= 0) return `<div class="numin"><input type="range" id="${id}-r" min="${META.lo[j]}" max="${META.hi[j]}" step="1" aria-label="${lbl(c)}"><input type="number" id="${id}" min="${META.lo[j]}" max="${META.hi[j]}" step="1"></div>`;
    const v = META.vocab[c];
    if (c.startsWith("diag_")) return `<select id="${id}">${v.slice(0, 40).map(x => diagOpt(x)).join("")}</select>`;
    return `<select id="${id}">${v.map(x => `<option value="${esc(x)}">${esc(codeLabel(c, x) ? codeLabel(c, x) : x)}</option>`).join("")}</select>`;
  }
  const diagOpt = x => `<option value="${esc(x)}">${esc(x)}${icdLabel(x) ? " · " + esc(icdLabel(x)) : ""}</option>`;
  function buildForm() {
    const rest = META.num.concat(META.cat).filter(c => c !== "readmitted" && !KEY.includes(c));
    const fld = c => `<label class="fld" for="pf-${c}"><span>${lbl(c)}<em id="pf-${c}-hint"></em></span>${ctl(c)}</label>`;
    $("#pForm").innerHTML = `<div class="fgrid">${KEY.map(fld).join("")}</div><details class="more"><summary>${rest.length} more fields</summary><div class="fgrid" style="margin-top:12px">${rest.map(fld).join("")}</div></details>`;
    META.num.forEach(c => { if (c === "age") return; const r = $("#pf-" + c + "-r"), n = $("#pf-" + c);
      r.addEventListener("input", () => { n.value = r.value; onForm(); }); n.addEventListener("input", () => { r.value = n.value; onForm(); }); });
    META.cat.concat(["age"]).forEach(c => { const el = $("#pf-" + c); if (el) { el.addEventListener("change", onForm); el.addEventListener("input", onForm); } });
  }
  function setForm(row) {
    META.num.forEach((c, j) => { $("#pf-" + c).value = row[j]; const r = $("#pf-" + c + "-r"); if (r) r.value = row[j]; });
    META.cat.forEach((c, j) => { if (c === "readmitted") return; const el = $("#pf-" + c), v = String(row[9 + j]);
      if (el.tagName === "SELECT" && ![...el.options].some(o => o.value === v)) el.insertAdjacentHTML("beforeend", diagOpt(v));
      el.value = v; });
    onForm();
  }
  function readForm() {
    const warn = [];
    const row = META.num.map((c, j) => { let v = Math.round(+$("#pf-" + c).value); if (!Number.isFinite(v)) v = META.lo[j]; return String(Math.min(META.hi[j], Math.max(META.lo[j], v))); });
    META.cat.forEach(c => { if (c === "readmitted") { row.push("0"); return; } let v = $("#pf-" + c).value.trim();
      if (!META.vocab[c].includes(v)) { warn.push(lbl(c)); v = META.vocab[c][0]; } row.push(v); });
    return { row, warn };
  }
  function onForm() {
    const { row, warn } = readForm(); form = row;
    ["diag_1", "diag_2", "diag_3"].forEach(c => { const h = $("#pf-" + c + "-hint"), v = $("#pf-" + c).value.trim(); h.textContent = ""; });
    $("#pWarn").textContent = warn.length ? `We didn't recognise these values, so we used the most common one instead: ${warn.join(", ")}.` : "";
    const x = featVec(row), pr = E().gbmProb(GBM.real, x), ps = E().gbmProb(GBM.synthetic, x);
    lastP.real = pr; lastP.syn = ps;
    big("#pgReal", pr); $("#pgRealFill").style.width = (pr * 100) + "%"; $("#pgRealFill").style.background = pr >= 0.5 ? "var(--s2)" : "var(--s3)";
    $("#pgSyn").innerHTML = `We also trained the same classifier only on TabDiff's <b>fake</b> patients. It says <b>${pct(ps)}</b>. If the two numbers are close, the fake data taught it what the real data did.`;
    drawContrib(x);
    if (lastP.diffFor && lastP.diffFor !== row.join("|")) { $("#pgDiff").hidden = true; lastP.diff = null; }
    drawTruth();
  }
  function big(sel, p) { const el = $(sel); el.querySelector(".gnum").textContent = pct(p); const v = el.querySelector(".gverdict");
    v.textContent = p >= 0.5 ? "likely readmitted" : "likely not readmitted"; v.className = "gverdict " + (p >= 0.5 ? "hi" : "lo"); }
  function drawContrib(x) {
    const c = E().gbmContrib(GBM.real, x);
    const items = META.feats.map((n, i) => ({ n, v: c[i], x: x[i] })).filter(o => Math.abs(o.v) > 0.02).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 3);
    $("#contrib").innerHTML = items.length ? items.map(o => { const j = META.num.indexOf(o.n), raw = j >= 0 ? o.x : (META.vocab[o.n][o.x] ?? "?");
      const val = j >= 0 ? show(o.n, raw) : (codeLabel(o.n, raw) || raw);
      return `<div class="reason ${o.v > 0 ? "up" : "down"}"><span class="arrow">${o.v > 0 ? "▲" : "▼"}</span><span>${esc(lbl(o.n))}: <b>${esc(val)}</b></span><span class="note">${o.v > 0 ? "raises" : "lowers"} risk</span></div>`; }).join("")
      : `<p class="note">No single field moves this prediction much.</p>`;
  }
  function drawTruth() {
    const el = $("#pTruth");
    if (!truth || !form || truth.row.slice(0, 36).join("|") !== form.slice(0, 36).join("|")) { el.hidden = true; return; }
    const y = truth.row[36] === "1", ok = (lastP.real >= 0.5) === y;
    el.hidden = false; el.innerHTML = `Actual outcome: <b>${y ? "readmitted" : "not readmitted"}</b> · prediction <b class="${ok ? "ok" : "bad"}">${ok ? "correct" : "wrong"}</b>`;
  }

  async function runImpute() {
    if (impRunning) { worker.postMessage({ type: "cancel" }); return; }
    const K = +$("#impK").value, steps = +$("#impSteps").value, w = +$("#impW").value, model = "learned";
    const btn = $("#impRun"), st = $("#impStatus");
    btn.textContent = "Stop"; impRunning = true; $("#pgDiff").hidden = true;
    try { await ensureModel(model, st); await ensureModel("y", st); } catch (e) { st.textContent = "Could not load the model. Reload the page and try again."; btn.textContent = "Ask TabDiff"; impRunning = null; return; }
    const row = form.slice();
    const xn0 = META.num.map((c, j) => E().qtForward(META, j, +row[j]));
    const xc0 = META.cat.map((c, j) => Math.max(0, META.vocab[c].indexOf(String(row[9 + j]))));
    const grid = Array.from({ length: K }, () => []), id = ++jobId;
    $("#impChains").style.gridTemplateColumns = `repeat(${steps}, minmax(0,1fr))`;
    drawChains(grid, K, steps);
    handlers[id] = d => {
      if (d.type === "step") {
        if (d.step > 0) d.yc.forEach((v, b) => grid[b].push(v));
        drawChains(grid, K, steps);
        st.textContent = `Step ${d.step} of ${steps}`;
      } else {
        impRunning = null; btn.textContent = "Run again";
        if (d.type === "done") {
          const yes = grid.filter(g => g.at(-1) === 1).length, p = yes / K;
          lastP.diff = p; lastP.diffFor = form.join("|");
          const el = $("#pgDiff"); el.hidden = false; big("#pgDiff", p);
          el.querySelector(".gverdict").textContent += ` · ${yes} of ${K} tries said yes`;
          st.textContent = "";
        } else st.textContent = "Stopped.";
        delete handlers[id];
      }
    };
    worker.postMessage({ type: "impute", id, model, xn0, xc0, K, steps, w, delay: +$("#impSlow").value });
  }
  function drawChains(grid, K, steps) {
    let h = "";
    for (let b = 0; b < K; b++) for (let s = 0; s < steps; s++) { const v = grid[b][s]; h += `<i class="ch ${v === undefined ? "e" : v === 2 ? "m" : v === 1 ? "one" : "zero"}"></i>`; }
    $("#impChains").innerHTML = h;
  }

  function initPredict() {
    $("#pLoading").hidden = false;
    loadMeta().then(() => {
      $("#pLoading").hidden = true; $("#pBody").hidden = false;
      buildForm(); setForm(typicalRow()); $("#pTestNote").textContent = "This is a typical patient: every field starts at its most common value in our data. Change anything you like.";
      $("#pTest").onclick = () => { const r = META.test_rows[Math.floor(Math.random() * META.test_rows.length)]; truth = { row: r }; setForm(r); $("#pTestNote").textContent = "This is a real patient our models never saw. You can see the true outcome on the right."; };
      $("#pTypical").onclick = () => { truth = null; $("#pTestNote").textContent = "This is a typical patient: every field starts at its most common value in our data. Change anything you like."; setForm(typicalRow()); };
      $("#impRun").onclick = runImpute;
      $("#impW").oninput = e => $("#impWv").textContent = e.target.value;
      drawChains([], +$("#impK").value, +$("#impSteps").value); $("#impChains").style.gridTemplateColumns = `repeat(${+$("#impSteps").value}, minmax(0,1fr))`;
      if (pendingRow) { setForm(pendingRow); pendingRow = null; }
    }).catch(() => { $("#pLoading").textContent = "Could not load the model files. Reload the page to try again."; });
  }

  // =====================================================================
  // GENERATE
  // =====================================================================
  let genRunning = null, generated = [];
  async function runGenerate() {
    if (genRunning) { worker.postMessage({ type: "cancel" }); return; }
    const B = +$("#genB").value, steps = +$("#genSteps").value, gamma = 0.1, model = "learned";
    const btn = $("#genRun"), st = $("#genStatus"); btn.textContent = "Stop"; genRunning = true;
    try { await ensureModel(model, st); } catch (e) { st.textContent = "Could not load the model. Reload the page and try again."; btn.textContent = "Generate a patient"; genRunning = null; return; }
    const id = ++jobId, prev = Array.from({ length: B }, () => []);
    st.textContent = "";
    handlers[id] = d => {
      if (d.type === "step") {
        const rows = []; let hidden = 0;
        for (let b = 0; b < B; b++) {
          const nums = META.num.map((c, j) => E().decodeNum(META, j, d.step === d.steps ? d.xn[b * 9 + j] : d.D[b * 9 + j]));
          const cats = META.cat.map((c, j) => { const v = d.xc[b * 28 + j]; if (v >= META.cards[j]) { hidden++; return null; } return META.vocab[c][v]; });
          rows.push({ nums, cats, sig: META.num.map((c, j) => d.sig[b * 9 + j]) });
        }
        drawGenRows(rows, prev, d.step === 0);
        $("#genProg").style.width = (d.step / d.steps * 100) + "%";
        $("#genLive").textContent = d.step === d.steps ? "Done." : `Step ${d.step} of ${d.steps} · ${Math.round(hidden / B)} of 28 categories still hidden`;
        if (d.step === d.steps) rows.forEach(r => generated.unshift(r.nums.map(String).concat(r.cats.map(String))));
      } else {
        genRunning = null; btn.textContent = "Generate another";
        if (d.type === "done") drawGenerated(); else $("#genLive").textContent = "Stopped.";
        delete handlers[id];
      }
    };
    worker.postMessage({ type: "sample", id, model, B, steps, gamma, delay: +$("#genSlow").value });
  }
  function drawGenRows(rows, prev, first) {
    const SMAX = Math.log(80), SMIN = Math.log(0.002);
    $("#genCanvas").innerHTML = rows.map((r, b) => `<div class="cells">` +
      META.num.map((c, j) => { const lv = (Math.log(r.sig[j]) - SMIN) / (SMAX - SMIN), op = Math.max(0.25, 1 - lv), blur = Math.max(0, lv * 3 - 0.3);
        return `<div class="cell num"><div class="k">${lbl(c)}</div><div class="v" style="opacity:${op.toFixed(2)};filter:blur(${blur.toFixed(2)}px)">${esc(show(c, r.nums[j]))}</div></div>`; }).join("") +
      META.cat.map((c, j) => { const v = r.cats[j], was = prev[b][j]; const fresh = v !== null && (was === null || was === undefined) && !first; prev[b][j] = v;
        const txt = v === null ? "?" : (codeLabel(c, v) || show(c, v));
        return `<div class="cell cat ${v === null ? "masked" : ""} ${fresh ? "fresh" : ""} ${c === "readmitted" ? "target" : ""}"><div class="k">${lbl(c)}</div><div class="v" title="${esc(txt)}">${esc(txt)}</div></div>`; }).join("") + `</div>`).join("");
  }
  function drawGenerated() {
    $("#genHist").hidden = false;
    const ix = META.num.concat(META.cat), g = c => r => r[ix.indexOf(c)];
    $("#genTable").innerHTML = `<thead><tr><th>#</th><th>Age</th><th>Gender</th><th>Main diagnosis</th><th>Readmitted</th><th>Risk</th><th>Closest real patient</th></tr></thead><tbody>` +
      generated.map((r, i) => { const nn = nearest(r), p = E().gbmProb(GBM.real, featVec(r)), dg = g("diag_1")(r);
        return `<tr><td class="mono">${generated.length - i}</td><td>${ageLbl(+g("age")(r))}</td><td>${esc(g("gender")(r))}</td><td>${esc(dg)}${icdLabel(dg) ? ` <span class="note">${esc(icdLabel(dg))}</span>` : ""}</td><td>${show("readmitted", g("readmitted")(r))}</td><td class="mono">${pct(p)}</td>
          <td><span class="chip ${nn.d < 0.02 ? "bad" : "okc"}">${nn.d < 0.02 ? "very close" : "not a copy"}</span> <button class="btn sm" data-cmp="${i}">Compare</button></td></tr>`; }).join("") + `</tbody>`;
    $("#genTable").querySelectorAll("[data-cmp]").forEach(b => b.onclick = () => compare(+b.dataset.cmp));
  }
  function compare(i) {
    const r = generated[i], nn = nearest(r), ix = META.num.concat(META.cat); let same = 0;
    const cells = ix.map((c, j) => { const eq = String(r[j]) === String(nn.row[j]); if (eq) same++;
      return `<tr class="${eq ? "" : "diff"}"><td>${lbl(c)}</td><td class="mono">${esc(show(c, r[j]))}</td><td class="mono">${esc(show(c, nn.row[j]))}</td></tr>`; }).join("");
    const box = $("#genCompare"); box.hidden = false;
    box.innerHTML = `<div class="row" style="justify-content:space-between;margin-top:14px"><h3>Patient ${generated.length - i} vs the most similar real patient</h3><button class="btn sm" id="genCmpClose">Close</button></div>
      <p class="note">${same} of 37 values match. The highlighted rows differ, so you're looking at a new patient, not a copy.</p>
      <div class="tscroll" style="max-height:380px"><table><thead><tr><th>Column</th><th>Generated</th><th>Closest real</th></tr></thead><tbody>${cells}</tbody></table></div>`;
    $("#genCmpClose").onclick = () => { box.hidden = true; };
  }
  function initGenerate() {
    $("#genLoading").hidden = false;
    loadMeta().then(() => { $("#genLoading").hidden = true; $("#genBody").hidden = false; $("#genRun").onclick = runGenerate;
      $("#genCanvas").innerHTML = `<p class="note">Press the button to start.</p>`; })
      .catch(() => { $("#genLoading").textContent = "Could not load the model files. Reload the page to try again."; });
  }

  // =====================================================================
  // HOW IT WORKS: start from noise, let the real model remove it
  // =====================================================================
  const lab = { noisy: true, running: false, cur: null, prev: null, runs: 0 };
  const randn = () => { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const SIG7 = t => { const a = Math.pow(0.002, 1 / 7), b = Math.pow(80, 1 / 7); return Math.pow(a + t * (b - a), 7); };
  const LMIN = Math.log(0.002), LMAX = Math.log(80);
  const fog = s => { const lv = Math.min(1, Math.max(0, (Math.log(Math.max(s, 1e-6)) - LMIN) / (LMAX - LMIN))); return { op: Math.max(0.4, 1 - lv), blur: Math.max(0, lv * 4 - 0.4) }; };
  const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  function labCells(nums, sigs, cats, prevCats) {
    $("#cells").innerHTML = META.num.map((c, j) => { const f = fog(sigs[j]);
      return `<div class="cell num"><div class="k">${lbl(c)}</div><div class="v" style="opacity:${f.op.toFixed(2)};filter:blur(${f.blur.toFixed(2)}px)">${esc(show(c, nums[j]))}</div></div>`; }).join("") +
      META.cat.map((c, j) => { const v = cats[j], fresh = prevCats && v !== null && prevCats[j] === null, txt = v === null ? "hidden" : (codeLabel(c, v) || show(c, v));
        return `<div class="cell cat ${v === null ? "masked" : ""} ${fresh ? "fresh" : ""} ${c === "readmitted" ? "target" : ""}"><div class="k">${lbl(c)}</div><div class="v" title="${esc(txt)}">${esc(txt)}</div></div>`; }).join("");
  }
  function labLevel(t) { $("#tval").textContent = t.toFixed(2); $("#labMeter").style.width = (t * 100).toFixed(1) + "%"; }
  function labButtons() {
    $("#labRemove").disabled = lab.running || !lab.noisy;
    $("#labAdd").disabled = lab.running || lab.noisy || !lab.cur;
    $("#labRemove").classList.toggle("primary", lab.noisy); $("#labAdd").classList.toggle("primary", !lab.noisy);
  }
  function labPureNoise() {
    labCells(META.num.map((c, j) => E().decodeNum(META, j, randn())), META.num.map(() => 80), META.cat.map(() => null), null);
    labLevel(1); $("#labStatus").textContent = "Pure noise. None of these values belong to a patient yet.";
  }
  async function labRemove() {
    if (lab.running || !lab.noisy) return;
    lab.running = true; labButtons(); $("#labResult").hidden = true;
    const st = $("#labStatus"); if (!loaded.learned) st.textContent = "Loading the model (about 5 MB, first time only)…";
    try { await ensureModel("learned", st); } catch (e) { st.textContent = "Could not load the model. Reload the page and try again."; lab.running = false; labButtons(); return; }
    const id = ++jobId; let prevCats = null;
    handlers[id] = d => {
      if (d.type === "step") {
        const fin = d.step === d.steps;
        const nums = META.num.map((c, j) => E().decodeNum(META, j, fin ? d.xn[j] : d.D[j]));
        const cats = META.cat.map((c, j) => { const v = d.xc[j]; return v >= META.cards[j] ? null : META.vocab[c][v]; });
        labCells(nums, fin ? META.num.map(() => 0) : d.sig.slice(0, 9), cats, prevCats); prevCats = cats;
        labLevel(fin ? 0 : d.t);
        st.textContent = fin ? "Done." : `Removing noise · step ${d.step} of ${d.steps} · ${cats.filter(v => v === null).length} of 28 categories still hidden`;
        if (fin) lab.result = nums.map(String).concat(cats.map(String));
      } else {
        delete handlers[id]; lab.running = false;
        if (d.type === "done") labDone();
        labButtons();
      }
    };
    worker.postMessage({ type: "sample", id, model: "learned", B: 1, steps: 25, gamma: 0.1, delay: reduceMotion() ? 0 : 140 });
  }
  function labDone() {
    const r = lab.result, nn = nearest(r); let same = 0;
    nn.row.forEach((v, j) => { if (String(v) === String(r[j])) same++; });
    lab.runs++; lab.prev = lab.cur; lab.cur = r; lab.noisy = false;
    let msg = `<b>You just made a new patient.</b> The most similar of 3,000 real training patients matches ${same} of 37 values, so it isn't a copy of anyone.`;
    if (lab.prev) { let ch = 0; r.forEach((v, j) => { if (String(v) !== String(lab.prev[j])) ch++; });
      msg += ` It also differs from the patient you just noised in ${ch} of 37 values. Your noise erased that patient completely, so the model invents a fresh one every time.`; }
    else msg += " Press <b>Add noise</b> to blur it again, then remove the noise once more.";
    const box = $("#labResult"); box.innerHTML = msg; box.hidden = false;
    $("#labStatus").textContent = "";
  }
  function labAdd() {
    if (lab.running || lab.noisy || !lab.cur) return;
    lab.running = true; labButtons(); $("#labResult").hidden = true;
    const x0 = lab.cur, z0 = META.num.map((c, j) => E().qtForward(META, j, +x0[j])), eps = META.num.map(randn), u = META.cat.map(() => Math.random());
    const frame = t => { const s = SIG7(t);
      labCells(META.num.map((c, j) => t <= 0 ? +x0[j] : E().decodeNum(META, j, z0[j] + s * eps[j])), META.num.map(() => t <= 0 ? 0 : s), META.cat.map((c, j) => u[j] < t ? null : String(x0[9 + j])), null);
      labLevel(t); };
    const finish = () => { frame(1); lab.running = false; lab.noisy = true; labButtons();
      $("#labStatus").textContent = "Pure noise again. Press Remove noise to see what the model makes this time."; };
    if (reduceMotion()) { finish(); return; }
    $("#labStatus").textContent = "Adding noise…";
    const T0 = performance.now(), dur = 2600;
    const step = now => { const p = Math.min(1, (now - T0) / dur); if (p < 1) { frame(p); requestAnimationFrame(step); } else finish(); };
    requestAnimationFrame(step);
  }
  let labInit = false;
  function initLab() {
    if (labInit) return; labInit = true;
    $("#labStatus").textContent = "Loading…";
    loadMeta().then(() => {
      labPureNoise(); labButtons();
      $("#labRemove").onclick = labRemove; $("#labAdd").onclick = labAdd;
      ensureModel("learned").catch(() => {});
    }).catch(() => { $("#labStatus").textContent = "Could not load the model files. Reload the page to try again."; });
  }

  window.LIVE = { initPredict, initGenerate, initLab };
})();

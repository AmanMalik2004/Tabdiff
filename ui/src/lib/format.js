// Labels, code meanings and number formatting shared by every page.

// Code meanings (UCI IDs_mapping.csv; ICD-9 categories)
export const ADM_TYPE = { 1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn", 5: "Not available", 6: "NULL", 7: "Trauma center", 8: "Not mapped" };
export const DISCH = { 1: "Discharged home", 2: "To short-term hospital", 3: "To skilled nursing facility", 4: "To intermediate care facility", 5: "To other inpatient care", 6: "Home with home health service", 7: "Left against medical advice", 11: "Expired", 13: "Hospice, home", 14: "Hospice, medical facility", 18: "NULL", 22: "To rehab facility", 25: "Not mapped" };
export const ADM_SRC = { 1: "Physician referral", 2: "Clinic referral", 4: "Transfer from hospital", 5: "Transfer from SNF", 6: "Transfer from other facility", 7: "Emergency room", 9: "Not available", 17: "NULL", 20: "Not mapped" };
export const ICD = {
  "250": "Diabetes", "276": "Fluid/electrolyte disorder", "401": "Hypertension", "403": "Hypertensive kidney disease", "410": "Heart attack",
  "414": "Coronary artery disease", "427": "Heart rhythm disorder", "428": "Heart failure", "434": "Stroke (artery occlusion)", "486": "Pneumonia",
  "491": "Chronic bronchitis", "496": "Chronic airway obstruction", "584": "Acute kidney failure", "599": "Urinary tract disorder", "682": "Cellulitis",
  "715": "Osteoarthritis", "780": "General symptoms", "786": "Chest/breathing symptoms", "996": "Implant complication", "38": "Septicemia (blood infection)",
  "518": "Respiratory failure", "577": "Pancreas disorder", "820": "Hip fracture", "493": "Asthma", "435": "Mini-stroke (TIA)", "574": "Gallstones",
  "562": "Diverticular disease", "296": "Mood disorder", "560": "Bowel obstruction", "440": "Hardened arteries", "433": "Narrowed neck arteries",
  "722": "Spinal disc disorder", "998": "Surgical complication", "578": "Stomach or bowel bleeding", "507": "Aspiration pneumonia", "789": "Abdominal symptoms",
  "453": "Vein blood clot", "V57": "Rehabilitation care", "250.8": "Diabetes, other complications", "250.6": "Diabetes, nerve damage",
  "250.7": "Diabetes, circulation problems", "250.13": "Diabetes, ketoacidosis", "250.11": "Diabetes, ketoacidosis", "250.02": "Diabetes, uncontrolled",
};
export const icdLabel = v => ICD[String(v)] || ICD[String(v).split(".")[0]] || "";
export const codeLabel = (c, v) =>
  c === "admission_type_id" ? ADM_TYPE[v] : c === "discharge_disposition_id" ? DISCH[v] : c === "admission_source_id" ? ADM_SRC[v] : c.startsWith("diag_") ? icdLabel(v) : "";

export const ageLbl = a => `${a * 10}–${a * 10 + 10}`;
/** Human-readable value for a column. */
export const show = (c, v) => c === "age" ? ageLbl(+v) : c === "readmitted" ? (String(v) === "1" ? "yes" : "no") : c === "change" ? (v === "Ch" ? "Yes" : v) : v;

export const LABEL = {
  age: "Age", gender: "Gender", race: "Race", time_in_hospital: "Days in hospital", number_inpatient: "Inpatient visits (past year)",
  number_emergency: "ER visits (past year)", number_outpatient: "Outpatient visits (past year)", num_medications: "Medications",
  number_diagnoses: "Diagnoses", diag_1: "Main diagnosis (ICD-9)", diag_2: "Second diagnosis", diag_3: "Third diagnosis", A1Cresult: "HbA1c result",
  max_glu_serum: "Glucose serum", insulin: "Insulin", num_lab_procedures: "Lab tests", num_procedures: "Procedures", admission_type_id: "Admission type",
  admission_source_id: "Admission source", discharge_disposition_id: "Discharged to", change: "Medication changed", diabetesMed: "On diabetes medication",
  readmitted: "Readmitted",
};
export const lbl = c => LABEL[c] || c;

export const f = (v, d = 3) => (v == null || Number.isNaN(+v)) ? "–" : Number(v).toFixed(d);
export const pct = p => Math.round(p * 100) + "%";

export const MODELS = ["TabDiff", "CTGAN", "TVAE"];
export const MCOL = { Real: "var(--real)", TabDiff: "var(--s1)", CTGAN: "var(--s2)", TVAE: "var(--s3)" };
export const reduceMotion = () => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Gower distance between two 37-value rows (9 numeric, then 28 categorical). */
export function gower(meta, a, b) {
  let s = 0;
  for (let j = 0; j < 9; j++) s += Math.abs(+a[j] - +b[j]) / Math.max(meta.hi[j] - meta.lo[j], 1e-9);
  for (let j = 9; j < 37; j++) s += a[j] === b[j] ? 0 : 1;
  return s / 37;
}
/** Closest of the 3,000 sampled training patients. */
export function nearest(meta, row) {
  let best = 1e9, bi = 0;
  meta.train_rows.forEach((r, i) => { const d = gower(meta, row, r); if (d < best) { best = d; bi = i; } });
  return { d: best, row: meta.train_rows[bi] };
}
/** Feature vector for the gradient-boosting classifiers (36 features, categorical as vocab index). */
export function featVec(meta, row) {
  const x = [];
  meta.num.forEach((c, j) => x.push(+row[j]));
  meta.cat.forEach((c, j) => { if (c === "readmitted") return; const k = meta.vocab[c].indexOf(String(row[9 + j])); x.push(k < 0 ? -1 : k); });
  return x;
}

// Loads the JSON files in public/data once and shares them across pages.
import { useEffect, useState } from "react";
import E from "../engine/engine.js";

const cache = {};
const url = name => `./data/${name}`;

export function loadJSON(name) {
  if (!cache[name]) cache[name] = fetch(url(name)).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status} for ${name}`); return r.json(); });
  return cache[name];
}
export function loadText(name) {
  return fetch(url(name)).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status} for ${name}`); return r.text(); });
}

/** Results of the FULL run (metrics, distributions, ablation, leakage, sample rows). */
export function useResults() { return useAsync(() => loadJSON("results.json")); }

/** Column metadata + the two exported readmission classifiers. */
export function useMeta() {
  return useAsync(() => Promise.all([loadJSON("meta.json"), loadJSON("gbm.json")]).then(([meta, gbm]) => ({ meta, gbm })));
}

function useAsync(fn) {
  const [state, set] = useState({ data: null, error: null });
  useEffect(() => { let live = true; fn().then(data => live && set({ data, error: null }), error => live && set({ data: null, error })); return () => { live = false; }; }, []);
  return state;
}

export { E };

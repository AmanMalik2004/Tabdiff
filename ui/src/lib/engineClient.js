// Talks to the engine worker: loads model weights once and streams denoising jobs.
// The worker is inlined into the bundle (?worker&inline), so it also runs from file:// and sandboxed pages.
import EngineWorker from "../engine/worker.js?worker&inline";
import { loadText } from "./data.js";

const MODEL_FILES = { learned: "model_learned.json", y: "model_y.json" };
let worker = null, jobId = 0;
const handlers = {}, loaded = {}, loading = {}, onLoaded = {};

function getWorker() {
  if (!worker) {
    worker = new EngineWorker();
    worker.onmessage = e => {
      const d = e.data;
      if (d.type === "loaded") { loaded[d.name] = true; (onLoaded[d.name] || (() => {}))(); }
      else if (handlers[d.id]) handlers[d.id](d);
    };
  }
  return worker;
}

export const isLoaded = name => !!loaded[name];

/** Load a model into the worker (once). */
export function ensureModel(name) {
  if (loaded[name]) return Promise.resolve();
  if (!loading[name]) loading[name] = (async () => {
    const text = await loadText(MODEL_FILES[name]);
    await new Promise(res => { onLoaded[name] = res; getWorker().postMessage({ type: "load", name, text }); });
  })();
  return loading[name];
}

/** Start a job; onMessage gets every step plus a final "done" or "cancelled". */
export function runJob(msg, onMessage) {
  const id = ++jobId;
  handlers[id] = d => { onMessage(d); if (d.type !== "step") delete handlers[id]; };
  getWorker().postMessage({ ...msg, id });
  return id;
}

export function cancelJobs() { if (worker) worker.postMessage({ type: "cancel" }); }

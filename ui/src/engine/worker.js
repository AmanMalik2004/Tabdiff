// Web Worker that runs the TabDiff engine off the main thread.
// Each job streams one message per denoising step so the UI can animate it.
import E from "./engine.js";

const models = {};
let cancel = false;
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function run(gen, id, serialize, delay) {
  cancel = false;
  const t0 = Date.now();
  for (const state of gen) {
    postMessage({ type: "step", id, ms: Date.now() - t0, ...serialize(state) });
    await sleep(delay || 0);
    if (cancel) { postMessage({ type: "cancelled", id }); return; }
  }
  postMessage({ type: "done", id, ms: Date.now() - t0 });
}

self.onmessage = e => {
  const m = e.data;
  if (m.type === "load") {
    models[m.name] = E.loadModel(JSON.parse(m.text));
    postMessage({ type: "loaded", name: m.name });
  } else if (m.type === "cancel") {
    cancel = true;
  } else if (m.type === "sample") {
    run(E.sample(models[m.model], m.B, m.steps, m.gamma), m.id,
      s => ({ step: s.step, steps: s.steps, t: s.t, xn: Array.from(s.xn), xc: Array.from(s.xc), D: Array.from(s.D), sig: Array.from(s.sig) }), m.delay);
  } else if (m.type === "impute") {
    run(E.impute(models[m.model], models.y, Float32Array.from(m.xn0), Int32Array.from(m.xc0), 27, m.K, m.steps, m.w), m.id,
      s => ({ step: s.step, steps: s.steps, yc: Array.from(s.yc), p1: s.p1 }), m.delay);
  }
};

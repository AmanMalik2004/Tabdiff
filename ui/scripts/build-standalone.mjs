// Packs the Vite build (dist/) into ONE html file that works with a double-click:
// the JS and CSS are inlined, and the data files are served from memory by a small fetch() shim.
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

const dist = "dist";
let html = readFileSync(join(dist, "index.html"), "utf8");
const safe = s => s.replace(/<\/script/gi, "<\\/script");

// inline the stylesheet(s)
html = html.replace(/<link rel="stylesheet"[^>]*href="\.\/(assets\/[^"]+\.css)"[^>]*>/g,
  (_, p) => `<style>${readFileSync(join(dist, p), "utf8")}</style>`);

// in-memory copies of public/data/*.json, returned by fetch("./data/<name>")
const files = Object.fromEntries(readdirSync(join(dist, "data")).map(n => [n, readFileSync(join(dist, "data", n), "utf8")]));
const shim = `<script>window.__FILES__=${safe(JSON.stringify(files))};(function(){const real=window.fetch&&window.fetch.bind(window);` +
  `window.fetch=function(u,o){const k=String(u).split("/").pop();const s=window.__FILES__[k];` +
  `if(s==null)return real?real(u,o):Promise.reject(new Error("missing "+k));` +
  `return Promise.resolve(new Response(s,{status:200,headers:{"Content-Type":"application/json"}}));};})();</script>`;

// inline the module script (after the shim)
html = html.replace(/<script type="module"[^>]*src="\.\/(assets\/[^"]+\.js)"[^>]*><\/script>/g,
  (_, p) => shim + `<script type="module">${safe(readFileSync(join(dist, p), "utf8"))}</script>`);

if (/src="\.\/assets|href="\.\/assets/.test(html)) throw new Error("an asset was not inlined");
const out = "TabDiff-Lab-standalone.html";
writeFileSync(out, html);
console.log(`wrote ${out} (${(html.length / 1e6).toFixed(1)} MB)`);

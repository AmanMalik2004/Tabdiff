# TabDiff Patient Lab

A React app for our TabDiff project (AI4009 Generative AI). It lets you:

- predict whether a diabetes patient will be readmitted,
- watch the trained diffusion model generate a patient from noise,
- see how diffusion works step by step,
- browse our results and play "Real or fake?".

The trained model runs entirely in your browser, in a Web Worker. Nothing is uploaded anywhere.

## Quickest way: open one file

Double-click **`TabDiff-Lab-standalone.html`**. You only need a browser (Chrome, Edge or Firefox), not Node.js.
It is about 7 MB because the model is packed inside it, so it can take a few seconds to open.
This is the file to send to friends.

## Running the React app

You need [Node.js](https://nodejs.org) 18 or newer.

```bash
cd ui
npm install        # first time only
npm run dev        # starts the app at http://localhost:5173
```

On Windows you can also double-click `run.bat`. It runs those commands for you, or opens the single-file version if Node.js is not installed.

| Command | What it does |
| --- | --- |
| `npm run dev` | Development server with hot reload |
| `npm run build` | Production build in `dist/` (a static site you can host anywhere) |
| `npm run preview` | Serves the production build locally |
| `npm run build:standalone` | Production build, then packs it into `TabDiff-Lab-standalone.html` |

## Project layout

| Path | What it is |
| --- | --- |
| `src/App.jsx` | App shell: header, tabs and hash routing (`#predict`, `#generate`, …) |
| `src/pages/` | One component per page: Home, Predict, Generate, HowItWorks, Fidelity, Schedules, Privacy, Game |
| `src/components/` | Shared pieces: SVG line and bar charts, the patient cell grid, tooltip and segmented control |
| `src/engine/engine.js` | TabDiff ported to JavaScript: the denoiser, sampler and guided imputation |
| `src/engine/worker.js` | Web Worker that runs the engine and streams every denoising step to the UI |
| `src/lib/` | Data loading, the worker client, labels and formatting |
| `src/styles.css` | Theme (light and dark) and layout |
| `public/data/` | Trained weights and results, loaded at runtime (see below) |
| `scripts/build-standalone.mjs` | Builds the single-file version |

### Data files (`public/data/`)

| File | What it is |
| --- | --- |
| `model_learned.json` | Trained TabDiff weights (main model, fp16) |
| `model_y.json` | Small helper model used when TabDiff fills in "Readmitted" |
| `gbm.json` | The two readmission classifiers (trained on real and on fake patients) |
| `meta.json` | Column names, value lists, quantile transforms and sample patients |
| `results.json` | Results of the FULL run shown on the Results and game pages |

Fonts load from Google Fonts when you are online; offline, the app falls back to system fonts.

This is a course demo, not a clinical tool.

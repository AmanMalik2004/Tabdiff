# TabDiff Patient Lab

An interactive page for our TabDiff project (AI4009 Generative AI). It lets you:

- predict whether a diabetes patient will be readmitted,
- watch the trained diffusion model generate a patient from noise,
- see how diffusion works step by step,
- browse our results and play "Real or fake?".

The trained model runs entirely in your browser. Nothing is uploaded anywhere.

## Quickest way: open one file

Double-click **`TabDiff-Lab-standalone.html`**. It opens in your browser and everything works.
It is about 7 MB because the model is packed inside it, so it can take a few seconds to open.

This is the file to send to friends: they only need a browser (Chrome, Edge or Firefox).

## Running the folder version

`index.html` loads the model files next to it, and browsers block that when you just double-click the file.
So run it through a small local web server:

**Windows:** double-click `run.bat`. It opens http://localhost:8000 in your browser.
Keep the black window open while you use the page.

**Any system with Python:**

```
cd path/to/tabdiff/ui
python -m http.server 8000
```

Then open http://localhost:8000 in your browser.

## Putting it online

The folder is a plain static website, so any static host works:

- **Netlify Drop** (app.netlify.com/drop): drag the `ui` folder onto the page and you get a public link.
- **GitHub Pages**: push the `ui` folder to a repository and turn on Pages in its settings.

## Files

| File | What it is |
| --- | --- |
| `index.html` | The page |
| `live.js` | Predict, Generate and How it works tabs |
| `engine.js` | TabDiff ported to JavaScript (runs the model) |
| `model_learned.json` | Trained TabDiff weights (main model) |
| `model_y.json` | Small helper model used when TabDiff fills in "Readmitted" |
| `gbm.json` | The two readmission classifiers (trained on real and on fake patients) |
| `meta.json` | Column names, value lists and sample patients |
| `TabDiff-Lab-standalone.html` | Everything above in one file |
| `run.bat` | Starts the local server on Windows |

Fonts load from Google Fonts when you are online; offline, the page falls back to system fonts.

This is a course demo, not a clinical tool.

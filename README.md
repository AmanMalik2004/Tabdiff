# TabDiff for Synthetic Patient Data

Privacy-aware synthetic patient records with a mixed-type diffusion model.
AI4009 Generative AI, Fall 2026.

**Group members:** Aman Malik (23K-0871) · Muhammad Ahsen Tahir (23K-0606) · Abdul Rehman (23K-0854)

We implemented a simplified version of TabDiff (Shi et al., ICLR 2025) from scratch in PyTorch and trained it on 61,059 hospital stays from the UCI Diabetes 130-US Hospitals dataset. Then we tested whether the synthetic patients it makes are realistic, useful for training a readmission classifier, and free of copied real patients. CTGAN and TVAE are the baselines.

## Results at a glance

| Metric | Goal | TabDiff (ours) | CTGAN | TVAE |
| --- | --- | --- | --- | --- |
| Column shape | higher | **0.993** | 0.926 | 0.874 |
| Trend error | lower | **0.027** | 0.133 | 0.221 |
| Real-vs-fake classifier AUC (C2ST) | 0.5 | **0.596** | 0.973 | 0.999 |
| Readmission AUC when trained on synthetic data (real data: 0.700) | higher | **0.687** | 0.609 | 0.629 |
| Membership-attack AUC | 0.5 | 0.505 | 0.504 | 0.505 |

TabDiff is the mean of 3 seeds. Two findings went against the paper:

- A single shared noise schedule beat the learned per-column schedules at every step count.
- With our implementation, classifier-free-guidance imputation showed no practically useful membership leak (attack AUC at most 0.509).

The full write-up is in [`report/TabDiff_Report.pdf`](report/TabDiff_Report.pdf).

## Second experiment: does the official TabDiff imputer leak?

Using the official TabDiff code, we asked whether its fill-in tool behaves differently for patients it was trained on. It does: the membership attack scores 0.70 (0.5 means no leak), while the usual check on synthetic data scores 0.51. See [`DIRECTION1_RESULTS.md`](DIRECTION1_RESULTS.md) for the full method and results, and [`TabDiff/experiments/cfg_leakage/`](TabDiff/experiments/cfg_leakage/) for the code.

## Repository layout

| Path | Contents |
| --- | --- |
| [`data/`](data/) | The UCI dataset (raw and processed), with licence and citation |
| [`notebook.ipynb`](notebook.ipynb) | Python notebook version of the pipeline |
| [`tabdiff.py`](tabdiff.py) | The whole pipeline: data preparation, TabDiff model, training, sampling, CTGAN/TVAE baselines, metrics, ablations and leakage study |
| [`tabdiff_modal.py`](tabdiff_modal.py) | Runs `tabdiff.py` on an A100 GPU through [Modal](https://modal.com) |
| [`report/`](report/) | Final report (PDF, Word and HTML) |
| [`results/`](results/) | Result tables (CSV) and figures from the FULL run |
| [`ui/`](ui/) | TabDiff Patient Lab: a React + Vite app that runs the trained model in the browser |
| [`Research Paper (TabDiff).pdf`](Research%20Paper%20%28TabDiff%29.pdf) | The research paper we followed (ICLR 2025) |
| [`TabDiff/`](TabDiff/) | Official TabDiff code (MIT licence) with our changes and the leakage experiment |
| [`DIRECTION1_RESULTS.md`](DIRECTION1_RESULTS.md), [`figures/direction1/`](figures/direction1/) | Write-up and figures of the official-code experiment |
| [`GenAI proposal.pdf`](GenAI%20proposal.pdf) | Original project proposal |

## Try the interactive lab

Download or clone the repository, then do one of the following:

- **Double-click `ui/TabDiff-Lab-standalone.html`.** Everything is packed into this one file, so it works in any browser without Node.js.
- **Run the React app** (needs [Node.js](https://nodejs.org) 18+): `cd ui`, then `npm install`, then `npm run dev`, and open http://localhost:5173. On Windows, `ui/run.bat` does this for you.

In the lab you can:

- predict readmission for a patient you enter;
- watch the model generate a patient from noise;
- see how diffusion removes noise step by step;
- browse the results and play "Real or fake?".

See [`ui/README.md`](ui/README.md) for details.

## Reproducing the results

The dataset is in [`data/`](data/); `tabdiff.py` also downloads it from the UCI repository automatically.

```bash
pip install modal
modal setup                                             # one-time login
modal run --detach tabdiff_modal.py --preset FULL       # about 4 hours on an A100-40GB
modal volume get tabdiff-out TabDiff_output_FULL.zip    # download all CSVs and figures
```

For a quick dry run, use `--preset QUICK`. You can also run `tabdiff.py` directly on any machine with a GPU: `PRESET=QUICK python tabdiff.py`.

Main dependencies: PyTorch, NumPy, pandas, scikit-learn, SciPy, Matplotlib and `ctgan`.

## References

1. J. Shi, M. Xu, H. Hua, H. Zhang, S. Ermon, J. Leskovec. *TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation.* ICLR 2025. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c882988ce5fac487974ee4f415b96a9-Abstract-Conference.html) · [arXiv:2410.20626](https://arxiv.org/abs/2410.20626)
2. L. Xu, M. Skoularidou, A. Cuesta-Infante, K. Veeramachaneni. *Modeling Tabular Data using Conditional GAN.* NeurIPS 2019.
3. B. Strack et al. *Impact of HbA1c Measurement on Hospital Readmission Rates.* BioMed Research International, 2014. 
4. J. Clore, K. Cios, J. DeShazo, B. Strack. [*Diabetes 130-US Hospitals for Years 1999-2008*](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008). UCI Machine Learning Repository. https://doi.org/10.24432/C5230J (CC BY 4.0).

This is a course project and demo, not a clinical tool.

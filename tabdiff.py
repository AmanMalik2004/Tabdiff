#!/usr/bin/env python
# coding: utf-8

# In[70]:

import matplotlib; matplotlib.use("Agg")

# In[71]:


# ---- 1a. Installs and imports -------------------------------------------------------------
import subprocess, sys, os, time, math, json, copy, random, warnings, zipfile, urllib.request, io
def _pip(*a): subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)
try:
    import ctgan  # baselines only
except Exception:
    _pip("ctgan")

import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.stats import ks_2samp
warnings.filterwarnings("ignore")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
print("device:", DEV, "| torch", torch.__version__)
if DEV == "cpu":
    print("WARNING: no GPU found. Use Runtime > Change runtime type > GPU, or only run PRESET='QUICK'.")

# In[72]:


# ---- 1b. Configuration (edit PRESET only) ----------------------------------------------------
PRESET = os.environ.get("PRESET", "QUICK")          # "QUICK" = dry run | "STANDARD" = main run | "FULL" = final run
USE_FAKE_DATA = False     # True = synthetic stand-in with the UCI schema (only for debugging without internet)
REUSE_CKPT = True         # reuse saved checkpoints if the runtime is still alive
OUT = "tabdiff_outputs"   # to survive Colab disconnects: mount Drive and set OUT="/content/drive/MyDrive/tabdiff_outputs"

PRESETS = {
 "QUICK": dict(subsample=12000, d=48,  layers=2, heads=4, bs=512,  iters=400,   y_iters=200,  steps=10, gammas=[0.0, 0.2],
               seeds=[0], ctgan_ep=2,   tvae_ep=2,   n_eval=3000,  leak_n=400,  K=3,  omegas=[0.0, 0.6, 4.0],
               nboot=30,  snap_fracs=[0.5, 1.0],            abl_steps=[5, 10],         omegas_len=[0.0, 4.0]),
 "STANDARD": dict(subsample=None, d=128, layers=3, heads=4, bs=4096, iters=12000, y_iters=3000, steps=50, gammas=[0.0, 0.1, 0.3],
               seeds=[0], ctgan_ep=60,  tvae_ep=60,  n_eval=10000, leak_n=8000, K=10, omegas=[0.0, 0.6, 4.0],
               nboot=100, snap_fracs=[0.25, 0.5, 0.75, 1.0], abl_steps=[10, 25, 50, 100], omegas_len=[0.0, 0.6, 4.0]),
 "FULL": dict(subsample=None, d=128, layers=4, heads=4, bs=4096, iters=30000, y_iters=8000, steps=50, gammas=[0.0, 0.1, 0.3],
               seeds=[0, 1, 2], ctgan_ep=150, tvae_ep=150, n_eval=20000, leak_n=None, K=20, omegas=[0.0, 0.3, 0.6, 1.0, 2.0, 4.0],
               nboot=200, snap_fracs=[0.25, 0.5, 0.75, 1.0], abl_steps=[10, 25, 50, 100], omegas_len=[0.0, 0.6, 4.0]),
}
P = PRESETS[PRESET]
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True); os.makedirs(f"{OUT}/ckpt", exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except Exception:
        pass
print("preset:", PRESET, {k: v for k, v in P.items() if k in ["d", "layers", "iters", "bs", "seeds", "steps"]})

# ## 2. Data: UCI Diabetes 130-US Hospitals
# We rebuild the 37-column table described in the proposal (9 numeric, 27 categorical, binary target `readmitted`) from the public UCI file, with a stratified 60/20/20 train/validation/test split (`random_state=42`). **You do not need the TabDiff repository or its data files.** Identifier-like and mostly-missing columns are dropped; age is ordinal-encoded as numeric; `?` becomes its own category; target = readmitted at all (`<30` or `>30`) vs not. The validation split is used only for sampler selection and ablations; the test split is used only for final reporting.

# In[73]:


# ---- 2a. Load raw data ------------------------------------------------------------------------
UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
LOCAL_CSV = "diabetic_data.csv"   # if the download fails: upload the UCI file here (left panel > Files)

NUM = ["num_lab_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
       "age", "time_in_hospital", "num_procedures", "number_diagnoses"]
CAT_BASE = ["race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
            "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult"]
MED_ALL = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
           "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
           "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
           "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
TARGET = "readmitted"

def make_fake_raw(n=6000, seed=0):
    """Stand-in with the UCI schema, only for debugging without internet."""
    r = np.random.default_rng(seed); d = {}
    d["race"] = r.choice(["Caucasian", "AfricanAmerican", "Hispanic", "?"], n, p=[.7, .2, .05, .05])
    d["gender"] = r.choice(["Female", "Male"], n)
    d["age"] = r.choice([f"[{10*i}-{10*i+10})" for i in range(10)], n)
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        d[c] = r.integers(1, 9, n)
    d["time_in_hospital"] = r.integers(1, 15, n)
    d["num_lab_procedures"] = np.clip(r.normal(43, 19, n), 1, 130).astype(int)
    d["num_procedures"] = r.integers(0, 7, n)
    d["num_medications"] = np.clip(r.normal(16, 8, n), 1, 80).astype(int)
    for c in ["number_outpatient", "number_emergency", "number_inpatient"]:
        d[c] = np.minimum(r.poisson(0.5, n), 20)
    codes = [str(x) for x in range(250, 330)] + ["V57", "?"]
    for c in ["diag_1", "diag_2", "diag_3"]:
        d[c] = r.choice(codes, n)
    d["number_diagnoses"] = r.integers(1, 16, n)
    d["max_glu_serum"] = r.choice(["None", ">200", ">300", "Norm"], n, p=[.9, .03, .02, .05])
    d["A1Cresult"] = r.choice(["None", ">7", ">8", "Norm"], n, p=[.8, .08, .08, .04])
    for i, c in enumerate(MED_ALL):
        p = [0.97 - 0.01 * i, 0.02, 0.005, 0.005] if i < 18 else [0.999, 0.001, 0.0, 0.0]
        p = np.array(p) / np.sum(p); d[c] = r.choice(["No", "Steady", "Up", "Down"], n, p=p)
    d["change"] = r.choice(["No", "Ch"], n); d["diabetesMed"] = r.choice(["Yes", "No"], n)
    z = 0.4 * d["number_inpatient"] + 0.05 * d["time_in_hospital"] + r.normal(0, 1, n)
    d[TARGET] = np.where(z > 1.4, "<30", np.where(z > 0.7, ">30", "NO"))
    return pd.DataFrame(d)

def load_raw():
    if USE_FAKE_DATA:
        print("USING FAKE DATA (debug only)"); return make_fake_raw()
    if os.path.exists(LOCAL_CSV):
        return pd.read_csv(LOCAL_CSV, keep_default_na=False, na_values=[])
    try:
        with urllib.request.urlopen(UCI_URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = [n for n in z.namelist() if n.endswith("diabetic_data.csv")][0]
        return pd.read_csv(z.open(name), keep_default_na=False, na_values=[])
    except Exception as e:
        print("download failed:", e)
    try:
        _pip("ucimlrepo"); from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=296)
        return pd.concat([ds.data.features, ds.data.targets], axis=1).fillna("None")
    except Exception as e:
        raise RuntimeError("Could not load the data. Upload diabetic_data.csv (UCI id 296) next to this notebook "
                           "and re-run, or set USE_FAKE_DATA=True to debug the pipeline.") from e

raw = load_raw()
print("raw shape:", raw.shape)

# In[74]:


# ---- 2b. Process to the 37-column table ----------------------------------------------------------
def process_raw(raw):
    df = raw.copy()
    meds = sorted(MED_ALL, key=lambda c: -int((df[c].astype(str) != "No").sum()))[:15]   # 15 most-used medication columns
    cat_feats = CAT_BASE + meds + ["change", "diabetesMed"]
    df["age"] = df["age"].astype(str).map(lambda a: int(a.split("-")[0].strip("[ ")) // 10)
    for c in NUM:
        df[c] = pd.to_numeric(df[c]).astype(int)
    for c in cat_feats:
        df[c] = df[c].astype(str).replace({"?": "empty", "nan": "empty"})
    df[TARGET] = (df[TARGET].astype(str) != "NO").astype(int).astype(str)
    cat = cat_feats + [TARGET]
    return df[NUM + cat].reset_index(drop=True), cat

data, CAT = process_raw(raw)
assert len(NUM) == 9 and len(CAT) == 28, (len(NUM), len(CAT))
if not USE_FAKE_DATA:
    assert data.shape[0] == 101766, data.shape
if P["subsample"] and P["subsample"] < len(data):
    data = data.sample(P["subsample"], random_state=0).reset_index(drop=True)
YCOL = CAT.index(TARGET)      # target = last categorical column
print("table:", data.shape, "| numeric:", len(NUM), "| categorical incl. target:", len(CAT))
print("positive rate:", round((data[TARGET] == "1").mean(), 4))
print("largest cardinalities:", data[CAT].nunique().sort_values(ascending=False).head(4).to_dict())

# stratified 60/20/20 split (random_state=42)
y_all = data[TARGET].values
idx = np.arange(len(data))
i_trv, i_te = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=42)
i_tr, i_va = train_test_split(i_trv, test_size=0.25, stratify=y_all[i_trv], random_state=42)
train_df, val_df, test_df = [data.iloc[i].reset_index(drop=True) for i in (i_tr, i_va, i_te)]
print("train/val/test:", len(train_df), len(val_df), len(test_df))
data.to_csv(f"{OUT}/processed_37cols.csv", index=False)

# ## 3. Preprocessing
# Numeric columns go through a quantile transform to a standard normal (fit on train only, as in the paper); categorical columns become integer codes (most frequent category = code 0) with one extra "mask" index per column. Unseen categories in validation/test rows are flagged and excluded from the leakage analysis.

# In[75]:


class TabPrep:
    def __init__(self, num, cat):
        self.num, self.cat = num, cat
    def fit(self, df):
        n = len(df)
        self.qt = QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n // 30, 1000), 10),
                                      subsample=int(1e9), random_state=0).fit(df[self.num].values.astype(float))
        self.lo = df[self.num].min().values.astype(float); self.hi = df[self.num].max().values.astype(float)
        self.vocab, self.idx = {}, {}
        for c in self.cat:
            if c == TARGET:
                v = ["0", "1"]
            else:
                vc = df[c].astype(str).value_counts()
                v = sorted(vc.index, key=lambda x: (-vc[x], x))
            self.vocab[c] = v; self.idx[c] = {x: i for i, x in enumerate(v)}
        self.cards = [len(self.vocab[c]) for c in self.cat]
        return self
    def codes(self, df):
        cols, unseen = [], np.zeros(len(df), bool)
        for c in self.cat:
            m = df[c].astype(str).map(self.idx[c])
            unseen |= m.isna().values
            cols.append(m.fillna(0).astype(int).values)
        return np.stack(cols, 1).astype(np.int64), unseen
    def transform(self, df):
        xn = self.qt.transform(df[self.num].values.astype(float)).astype(np.float32)
        xc, unseen = self.codes(df)
        return xn, xc, unseen
    def inverse(self, xn, xc):
        x = self.qt.inverse_transform(np.asarray(xn, dtype=float))
        x = np.clip(np.rint(x), self.lo, self.hi).astype(int)
        out = pd.DataFrame(x, columns=self.num)
        for j, c in enumerate(self.cat):
            v = np.array(self.vocab[c], dtype=object)
            out[c] = v[np.clip(np.asarray(xc)[:, j], 0, len(v) - 1)]
        return out[self.num + self.cat]
    def ordinal(self, df):   # for tree models / two-sample tests
        o = df[self.num].copy().astype(float)
        for c in self.cat:
            o[c] = df[c].astype(str).map(self.idx[c]).fillna(-1).astype(float)
        return o
    def raw_num01(self, df):
        return ((df[self.num].values.astype(float) - self.lo) / np.maximum(self.hi - self.lo, 1e-9)).astype(np.float32)

prep = TabPrep(NUM, CAT).fit(train_df)
Xn_tr, Xc_tr, _ = prep.transform(train_df)
print("cardinalities (top 5):", sorted(prep.cards, reverse=True)[:5], "| total one-hot width:", sum(prep.cards))
# round-trip check
rt = prep.inverse(*prep.transform(train_df.head(500))[:2])
print("round-trip exact match, numeric:", float((rt[NUM].values == train_df.head(500)[NUM].values).mean()),
      "| categorical:", float((rt[CAT].values == train_df.head(500)[CAT].values).mean()))

# ## 4. Our TabDiff implementation
# Design (all written by us from the paper's description):
# 
# - **Joint continuous-time diffusion** over t in (0, 1]: numeric columns use EDM-style Gaussian noise (variance-exploding, Karras preconditioning); categorical columns use **masked (absorbing-state) diffusion**.
# - **Feature-wise learnable schedules.** Numeric column j has a power-mean schedule `sigma_j(t) = (smin^(1/rho_j) + t (smax^(1/rho_j) - smin^(1/rho_j)))^rho_j` with learnable `rho_j`. Categorical column j has mask probability `m_j(t) = t^(k_j)` with learnable `k_j`; its ELBO weight is `k_j / t`. `rho_j` is trained by reparameterisation; because the mask is a discrete sample, `k_j` is trained with an unbiased score-function (REINFORCE) estimator with a batch-mean baseline. The "shared" variant uses one fixed `rho = 7`, `k = 1` for every column.
# - **Transformer denoiser.** One token per column (linear tokenizer for numeric, embedding for categorical, plus a column embedding), pre-norm transformer blocks with adaptive-LayerNorm time conditioning (adaLN-Zero), one output head per column. Numeric tokens also receive the EDM noise-level feature `log(sigma_j)/4`.
# - **Training:** AdamW, warm-up + cosine learning rate, EMA of weights, fp16 autocast on GPU, categorical loss weight annealed from 1 to 0.1 (so numeric precision dominates late in training without freezing the categorical heads).
# - **Mixed-type stochastic sampler:** Heun second-order steps for numerics, ancestral unmasking for categoricals, plus a "churn" step that re-injects Gaussian noise into numerics and **re-masks** already revealed categoricals (controlled by `gamma`; `gamma = 0` is deterministic).
# - **Classifier-free guidance for imputation.** A conditional model (all columns, target masked) and an unconditional target-only model; guided log-probabilities `(1 + w) log p_cond - w log p_uncond`. Known columns are re-noised to the current level at every step ("x_t" conditioning).

# In[76]:


TMIN = 1e-3

def _logit(p): return math.log(p / (1 - p))

class Schedules(nn.Module):
    """Feature-wise noise schedules. learn=False gives fixed (shared) schedules."""
    def __init__(self, n_num, n_cat, learn=True, rho0=7.0, k0=1.0, smin=0.002, smax=80.0,
                 rho_rng=(1.0, 20.0), k_rng=(0.5, 4.0)):
        super().__init__()
        self.smin, self.smax, self.rho_rng, self.k_rng, self.learn = smin, smax, rho_rng, k_rng, bool(learn)
        r0 = torch.as_tensor(rho0, dtype=torch.float32).expand(n_num).clone()
        k0_ = torch.as_tensor(k0, dtype=torch.float32).reshape(-1).expand(n_cat).clone() if n_cat else torch.zeros(0)
        def raw(v, rng):
            p = ((v - rng[0]) / (rng[1] - rng[0])).clamp(1e-4, 1 - 1e-4)
            return torch.log(p / (1 - p))
        self.rho_raw = nn.Parameter(raw(r0, rho_rng), requires_grad=self.learn)
        self.k_raw = nn.Parameter(raw(k0_, k_rng), requires_grad=self.learn)
    def rho(self): lo, hi = self.rho_rng; return lo + (hi - lo) * torch.sigmoid(self.rho_raw)
    def k(self): lo, hi = self.k_rng; return lo + (hi - lo) * torch.sigmoid(self.k_raw)
    def sigma(self, t):                      # [B] -> [B, n_num]
        r = self.rho()[None]; a = self.smin ** (1.0 / r); b = self.smax ** (1.0 / r)
        return (a + t[:, None] * (b - a)) ** r
    def mask_prob(self, t):                  # [B] -> [B, n_cat]
        return t[:, None] ** self.k()[None]

def tembed(t, d):
    half = d // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = 1000.0 * t[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__(); self.h = heads
        self.n1 = nn.LayerNorm(d, elementwise_affine=False); self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d); nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)
    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.ada(F.silu(c))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + g1) + s1
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + a1 * self.proj(o)
        h = self.n2(x) * (1 + g2) + s2
        return x + a2 * self.mlp(h)

class Denoiser(nn.Module):
    def __init__(self, n_num, cards, d=128, layers=4, heads=4):
        super().__init__()
        self.n_num, self.cards, n_cat = n_num, list(cards), len(cards)
        self.num_w = nn.Parameter(torch.randn(n_num, d) * 0.02); self.num_b = nn.Parameter(torch.zeros(n_num, d))
        self.num_u = nn.Parameter(torch.randn(n_num, d) * 0.02)
        self.emb = nn.ModuleList([nn.Embedding(K + 1, d) for K in self.cards])      # +1 = mask token
        self.col_emb = nn.Parameter(torch.randn(n_num + n_cat, d) * 0.02)
        self.d = d
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.num_out = nn.Parameter(torch.randn(n_num, d) * 0.02); self.num_out_b = nn.Parameter(torch.zeros(n_num))
        self.heads = nn.ModuleList([nn.Linear(d, K) for K in self.cards])
    def forward(self, xn, csig, xc, t):
        toks = []
        if self.n_num:
            toks.append(xn[:, :, None] * self.num_w + self.num_b + csig[:, :, None] * self.num_u)
        if self.cards:
            toks.append(torch.stack([e(xc[:, j]) for j, e in enumerate(self.emb)], 1))
        h = torch.cat(toks, 1) + self.col_emb
        c = self.t_mlp(tembed(t, self.d))
        for b in self.blocks: h = b(h, c)
        h = self.norm(h)
        f = (h[:, :self.n_num] * self.num_out).sum(-1) + self.num_out_b if self.n_num else h.new_zeros(h.shape[0], 0)
        logits = [hd(h[:, self.n_num + j]) for j, hd in enumerate(self.heads)]
        return f, logits

class TabDiff(nn.Module):
    def __init__(self, n_num, cards, schedule="per_column", d=128, layers=4, heads=4, sdata=1.0, k_fixed=None):
        super().__init__()
        self.n_num, self.cards, self.sdata, self.amp = n_num, list(cards), sdata, False
        learn = (schedule == "per_column") and (k_fixed is None)
        self.sched = Schedules(n_num, len(cards), learn=learn, k0=1.0 if k_fixed is None else k_fixed)
        self.net = Denoiser(n_num, cards, d, layers, heads)
        self.register_buffer("mask_id", torch.tensor(self.cards, dtype=torch.long))
    def predict(self, xt, xc, t, sig=None):
        if sig is None: sig = self.sched.sigma(t)
        sd = self.sdata; s2 = sig ** 2 + sd ** 2
        c_skip, c_out, c_in, csig = sd ** 2 / s2, sig * sd / s2.sqrt(), 1.0 / s2.sqrt(), sig.log() / 4.0
        with torch.autocast(device_type=xt.device.type, dtype=torch.float16, enabled=bool(self.amp and xt.device.type == "cuda")):
            f, logits = self.net(c_in * xt, csig, xc, t)
        return c_skip * xt + c_out * f.float(), logits
    def loss(self, xn, xc, lam_cat=1.0):
        B, dev = xn.shape[0], xn.device
        t = TMIN + (1 - TMIN) * ((torch.rand(B, device=dev) + torch.arange(B, device=dev)) / B)[torch.randperm(B, device=dev)]
        sig = self.sched.sigma(t)
        xt = xn + sig * torch.randn_like(xn)
        mp = self.sched.mask_prob(t)
        mask = torch.rand_like(mp) < mp.detach()
        xct = torch.where(mask, self.mask_id[None].expand_as(xc), xc)
        D, logits = self.predict(xt, xct, t, sig=sig)
        if self.n_num:
            w = (sig ** 2 + self.sdata ** 2) / (sig * self.sdata) ** 2
            l_num = (w * (D - xn) ** 2).mean()
        else:
            l_num = xn.new_zeros(())
        ce = torch.stack([F.cross_entropy(lg.float(), xc[:, j], reduction="none") for j, lg in enumerate(logits)], 1)
        wc = self.sched.k()[None] / t[:, None]
        base = mask.float() * ce
        l_net = (wc.detach() * base).mean()
        l_cat = l_net
        if self.sched.learn:
            reward = (wc.detach() * base).detach()
            mpc = mp.clamp(1e-6, 1 - 1e-6)
            logq = torch.where(mask, mpc.log(), (1 - mpc).log())
            sur = (wc * base.detach()).mean() + ((reward - reward.mean(0, keepdim=True)) * logq).mean()
            l_cat = l_net + (sur - sur.detach())        # value unchanged; adds the schedule gradient only
        return l_num + lam_cat * l_cat, l_num.detach(), l_net.detach()

    def _unmask(self, xc, logits, p_un):
        for j in range(len(self.cards)):
            go = (xc[:, j] == self.cards[j]) & (torch.rand(xc.shape[0], device=xc.device) < p_un[:, j])
            if go.any():
                xc[go, j] = torch.multinomial(F.softmax(logits[j][go].float(), -1), 1).squeeze(1)
        return xc

    @torch.no_grad()
    def sample(self, n, steps=50, gamma=0.0, snoise=1.0, heun=True):
        dev = next(self.parameters()).device
        ts = torch.linspace(1.0, TMIN, steps + 1, device=dev); ones = torch.ones(n, device=dev)
        xn = torch.randn(n, self.n_num, device=dev) * self.sched.sigma(ones)
        xc = self.mask_id[None].repeat(n, 1)
        for i in range(steps):
            t, s = ts[i], ts[i + 1]; tt = ones * t; ss = ones * s
            if gamma > 0 and i > 0:                                  # mixed-type churn: add noise + re-mask
                tth = ones * torch.clamp(t * (1 + gamma), max=1.0)
                if self.n_num:
                    add = (self.sched.sigma(tth) ** 2 - self.sched.sigma(tt) ** 2).clamp(min=0).sqrt()
                    xn = xn + snoise * add * torch.randn_like(xn)
                mt, mh = self.sched.mask_prob(tt), self.sched.mask_prob(tth)
                p_re = ((mh - mt) / (1 - mt).clamp(min=1e-6)).clamp(0, 1)
                re = (xc != self.mask_id[None]) & (torch.rand_like(p_re) < p_re)
                xc = torch.where(re, self.mask_id[None].expand_as(xc), xc); tt = tth
            sig_c, sig_n = self.sched.sigma(tt), self.sched.sigma(ss)
            D, logits = self.predict(xn, xc, tt, sig=sig_c)
            if self.n_num:
                d1 = (xn - D) / sig_c; x_next = xn + (sig_n - sig_c) * d1
                if heun:
                    D2, _ = self.predict(x_next, xc, ss, sig=sig_n)
                    x_next = xn + (sig_n - sig_c) * 0.5 * (d1 + (x_next - D2) / sig_n)
                xn = x_next
            mc, mn = self.sched.mask_prob(tt), self.sched.mask_prob(ss)
            p_un = ((mc - mn) / mc.clamp(min=1e-12)).clamp(0, 1)
            if i == steps - 1: p_un = torch.ones_like(p_un)
            xc = self._unmask(xc, logits, p_un)
        if self.n_num:
            xn, _ = self.predict(xn, xc, ones * ts[-1])
        return xn, xc

    @torch.no_grad()
    def impute(self, xn0, xc0, ycol, steps=50, w=0.0, ymodel=None):
        """Impute categorical column `ycol` given all other (clean) columns, with optional classifier-free guidance."""
        m, dev = xn0.shape[0], xn0.device
        ts = torch.linspace(1.0, TMIN, steps + 1, device=dev); Ky = self.cards[ycol]
        yc = torch.full((m,), Ky, dtype=torch.long, device=dev)
        for i in range(steps):
            tt = torch.full((m,), float(ts[i]), device=dev); ss = torch.full((m,), float(ts[i + 1]), device=dev)
            xt = xn0 + self.sched.sigma(tt) * torch.randn_like(xn0) if self.n_num else xn0
            mp = self.sched.mask_prob(tt)
            xct = torch.where(torch.rand_like(mp) < mp, self.mask_id[None].expand_as(xc0), xc0).clone()
            xct[:, ycol] = yc
            _, logits = self.predict(xt, xct, tt)
            lp = F.log_softmax(logits[ycol].float(), -1)
            if w > 0 and ymodel is not None:
                _, lu = ymodel.predict(xn0[:, :0], yc[:, None], tt)
                lp = F.log_softmax((1 + w) * lp - w * F.log_softmax(lu[0].float(), -1), -1)
            my_t, my_s = mp[:, ycol], self.sched.mask_prob(ss)[:, ycol]
            p_un = ((my_t - my_s) / my_t.clamp(min=1e-12)).clamp(0, 1)
            if i == steps - 1: p_un = torch.ones_like(p_un)
            go = (yc == Ky) & (torch.rand(m, device=dev) < p_un)
            if go.any():
                yc[go] = torch.multinomial(lp[go].exp(), 1).squeeze(1)
        return yc

n_params = sum(p.numel() for p in TabDiff(len(NUM), prep.cards, d=P["d"], layers=P["layers"], heads=P["heads"]).parameters())
print(f"TabDiff (ours): {n_params/1e6:.2f} M parameters")

# ## 5. Training
# Both schedule variants are trained on the **real training split only**. The main model uses per-column learnable schedules; the ablation arm uses one shared fixed schedule. A small target-only model is trained for classifier-free guidance. Checkpoints are saved in `tabdiff_outputs/ckpt/`.

# In[77]:


def fit(model, xn, xc, iters, bs, lr=5e-4, tag="model", snap_fracs=(), ema_decay=0.999, lam_end=0.1, warm=200):
    model.to(DEV).train(); model.amp = AMP
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    try: scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except Exception: scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    mp_, ep_ = list(model.parameters()), list(ema.parameters())
    n, hist, snaps, t0 = xn.shape[0], [], {}, time.time()
    snap_at = {int(round(f * iters)): f for f in snap_fracs}
    log_every = max(1, iters // 10)
    for it in range(iters):
        lr_now = lr * min(1.0, (it + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / iters)))
        for g in opt.param_groups: g["lr"] = lr_now
        idx = torch.randint(0, n, (min(bs, n),), device=DEV)
        lam = 1.0 + (lam_end - 1.0) * it / max(1, iters - 1)
        loss, ln, lc = model.loss(xn[idx], xc[idx], lam)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        with torch.no_grad():
            dec = min(ema_decay, (1 + it) / (10 + it))
            torch._foreach_mul_(ep_, dec); torch._foreach_add_(ep_, [p.detach() for p in mp_], alpha=1 - dec)
        hist.append(torch.stack([loss.detach().float(), ln.float(), lc.float()]))
        if (it + 1) in snap_at:
            snaps[snap_at[it + 1]] = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        if (it + 1) % log_every == 0 or it == 0:
            el = time.time() - t0
            print(f"[{tag}] it {it+1}/{iters} | loss {float(loss):.3f} num {float(ln):.3f} cat {float(lc):.3f} | "
                  f"{el/60:.1f} min elapsed, ~{el/(it+1)*(iters-it-1)/60:.1f} min left", flush=True)
    return ema, torch.stack(hist).cpu().numpy(), snaps

def build(schedule, n_num=None, cards=None, **kw):
    return TabDiff(len(NUM) if n_num is None else n_num, prep.cards if cards is None else cards, schedule,
                   d=kw.get("d", P["d"]), layers=kw.get("layers", P["layers"]), heads=kw.get("heads", P["heads"]),
                   k_fixed=kw.get("k_fixed"))

def get_or_train(tag, schedule, seed, xn, xc, iters, snap_fracs=(), **kw):
    path = f"{OUT}/ckpt/{tag}_{PRESET}.pt"
    if REUSE_CKPT and os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = build(schedule, **ck["build"]).to(DEV).eval(); m.load_state_dict(ck["ema"]); m.amp = AMP
        print(f"[{tag}] loaded checkpoint"); return m, ck["hist"], ck["snaps"]
    set_seed(seed)
    b = dict(kw.get("build", {}))
    m = build(schedule, **b)
    ema, hist, snaps = fit(m, xn, xc, iters, kw.get("bs", P["bs"]), tag=tag, snap_fracs=snap_fracs)
    torch.save(dict(ema=ema.state_dict(), hist=hist, snaps=snaps, build=b), path)
    return ema, hist, snaps

xn_tr = torch.tensor(Xn_tr, device=DEV); xc_tr = torch.tensor(Xc_tr, device=DEV)
runs = {}
for seed in P["seeds"]:
    first = seed == P["seeds"][0]
    ema, hist, snaps = get_or_train(f"tabdiff_percol_s{seed}", "per_column", seed, xn_tr, xc_tr, P["iters"],
                                    snap_fracs=P["snap_fracs"] if first else ())
    k_y = ema.sched.k()[YCOL].detach().cpu().reshape(1)
    yb = dict(n_num=0, cards=[2], d=64, layers=2, heads=4, k_fixed=k_y)
    yema, yhist, _ = get_or_train(f"yonly_s{seed}", "shared", seed, xn_tr[:, :0], xc_tr[:, [YCOL]], P["y_iters"],
                                  build=yb, bs=P["bs"])
    runs[seed] = dict(model=ema, hist=hist, snaps=snaps, ymodel=yema)

# ablation arm: one shared, fixed schedule for all columns (same seed, same budget)
shared_model, shared_hist, _ = get_or_train(f"tabdiff_shared_s{P['seeds'][0]}", "shared", P["seeds"][0], xn_tr, xc_tr, P["iters"])
main_seed = P["seeds"][0]; main = runs[main_seed]["model"]
print("done training.")

# In[78]:


# training curves + learned schedules
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
sm = lambda a, w=max(1, P["iters"] // 100): np.convolve(a, np.ones(w) / w, mode="valid")
ax[0].plot(sm(runs[main_seed]["hist"][:, 1]), label="numeric loss"); ax[0].set_yscale("log"); ax[0].set_title("Numeric loss (per-column model)")
ax[1].plot(sm(runs[main_seed]["hist"][:, 2]), color="C1"); ax[1].set_title("Categorical loss (per-column model)")
rho = main.sched.rho().detach().cpu().numpy(); k = main.sched.k().detach().cpu().numpy()
ax[2].bar(range(len(rho)), rho); ax[2].axhline(7, ls="--", c="k", lw=1); ax[2].set_xticks(range(len(NUM)))
ax[2].set_xticklabels([c.replace("number_", "n_").replace("num_", "n_") for c in NUM], rotation=70, fontsize=7)
ax[2].set_title("Learned rho per numeric column (dashed = shared init 7)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/training_and_schedules.png", dpi=150); plt.show()
print("learned k per categorical column (min/median/max):", k.min().round(2), np.median(k).round(2), k.max().round(2))
print("target column k:", float(k[YCOL]))

# ## 6. Baselines: CTGAN and TVAE (same split)
# These two come from the `ctgan` library (Xu et al., 2019); they are trained on exactly the same real training split. Epoch counts are set by the preset.

# In[2]:


def fix_numeric(df):
    df = df.copy()
    for j, c in enumerate(NUM):
        df[c] = np.clip(np.rint(df[c].astype(float).values), prep.lo[j], prep.hi[j]).astype(int)
    for c in CAT:
        df[c] = df[c].astype(str)
    return df[NUM + CAT]

baselines = {}
try:
    from ctgan import CTGAN, TVAE
    for kind, ep in [("CTGAN", P["ctgan_ep"]), ("TVAE", P["tvae_ep"])]:
        path = f"{OUT}/synthetic_{kind}_{PRESET}.csv"
        if REUSE_CKPT and os.path.exists(path):
            baselines[kind] = pd.read_csv(path, dtype={c: str for c in CAT}); print(kind, "loaded from disk"); continue
        set_seed(0); t0 = time.time()
        m = CTGAN(epochs=ep, batch_size=500, verbose=False) if kind == "CTGAN" else TVAE(epochs=ep, batch_size=500)
        m.fit(train_df, discrete_columns=CAT)
        baselines[kind] = fix_numeric(m.sample(len(train_df)))
        baselines[kind].to_csv(path, index=False)
        print(f"{kind}: {ep} epochs, {(time.time()-t0)/60:.1f} min")
except Exception as e:
    print("WARNING: baselines skipped ->", repr(e))

# ## 7. Evaluation metrics (all written by us)
# - **Fidelity.** *Shape*: 1 - KS statistic (numeric) / 1 - total variation (categorical), averaged over columns. *Trend error*: pairwise column dependence, `1 - mean score` (numeric pairs: 1 - |Pearson difference|/2; other pairs: 1 - total variation between contingency tables, numeric columns binned in 10 quantile bins). *C2ST AUC*: a gradient-boosting classifier tries to tell real from synthetic rows (0.5 is ideal). *Alpha-precision / beta-recall*: our approximation of Alaa et al. (2022) in a one-class (Deep-SVDD) embedding; integrated deviation from the ideal curves, 1 is best. These are our own re-implementations, so absolute values are not numerically identical to published toolkits.
# - **Utility.** Train a readmission classifier on synthetic data, test on the real test split (AUC, accuracy), plus demographic-parity gaps by gender and race. The real-train row is the upper bound.
# - **Privacy.** Distance to closest record (Gower distance, mixed types): `dcr_share` = share of synthetic rows closer to a training row than to a holdout test row (0.5 is ideal; above 0.5 suggests memorisation); `dcr_mia_auc` = AUC of a membership attack that scores a row by its distance to the synthetic data (0.5 is ideal).

# In[ ]:


def col_shape(real, syn):
    s = []
    for c in NUM:
        s.append(1 - ks_2samp(real[c].values, syn[c].values).statistic)
    for c in CAT:
        pr, ps = real[c].astype(str).value_counts(normalize=True), syn[c].astype(str).value_counts(normalize=True)
        ix = pr.index.union(ps.index)
        s.append(1 - 0.5 * np.abs(pr.reindex(ix, fill_value=0) - ps.reindex(ix, fill_value=0)).sum())
    return float(np.mean(s))

def _codes_for_trend(df, ref, bins=10):
    cols, Ks = [], []
    for c in NUM:
        edges = np.unique(np.quantile(ref[c].values, np.linspace(0, 1, bins + 1)[1:-1]))
        cols.append(np.digitize(df[c].values, edges)); Ks.append(len(edges) + 1)
    for c in CAT:
        K = len(prep.vocab[c])
        cols.append(df[c].astype(str).map(prep.idx[c]).fillna(K).astype(int).values); Ks.append(K + 1)
    return cols, Ks

def trend(real, syn, max_rows=20000, seed=0):
    r = real.sample(min(len(real), max_rows), random_state=seed); s = syn.sample(min(len(syn), max_rows), random_state=seed)
    cr, K = _codes_for_trend(r, real); cs, _ = _codes_for_trend(s, real)
    p, sc = len(NUM) + len(CAT), []
    for i in range(p):
        for j in range(i + 1, p):
            if j < len(NUM):                      # numeric-numeric: Pearson
                a = np.corrcoef(r[NUM[i]].values, r[NUM[j]].values)[0, 1]; b = np.corrcoef(s[NUM[i]].values, s[NUM[j]].values)[0, 1]
                a = 0.0 if np.isnan(a) else a; b = 0.0 if np.isnan(b) else b
                sc.append(1 - abs(a - b) / 2)
            else:                                 # contingency similarity
                Kb = K[j]
                tr = np.bincount(cr[i] * Kb + cr[j], minlength=K[i] * Kb) / len(r)
                ts = np.bincount(cs[i] * Kb + cs[j], minlength=K[i] * Kb) / len(s)
                sc.append(1 - 0.5 * np.abs(tr - ts).sum())
    return float(np.mean(sc))

def c2st(real, syn, n=None, seed=0):
    n = min(len(real), len(syn), n or 10000)
    a = prep.ordinal(real.sample(n, random_state=seed)); b = prep.ordinal(syn.sample(n, random_state=seed))
    X = pd.concat([a, b]).values; y = np.r_[np.zeros(n), np.ones(n)]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))

FEATS = [c for c in NUM + CAT if c != TARGET]
def utility(train_like, test, seed=0):
    ya = train_like[TARGET].astype(int).values
    if len(np.unique(ya)) < 2:
        return dict(util_auc=np.nan, util_acc=np.nan, dp_gap_gender=np.nan, dp_gap_race=np.nan)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(prep.ordinal(train_like)[FEATS], ya)
    yt = test[TARGET].astype(int).values
    p = clf.predict_proba(prep.ordinal(test)[FEATS])[:, 1]; pred = p > 0.5
    out = dict(util_auc=float(roc_auc_score(yt, p)), util_acc=float(accuracy_score(yt, pred)))
    g = test["gender"].astype(str).values
    rates = [pred[g == v].mean() for v in ["Female", "Male"] if (g == v).sum() > 30]
    out["dp_gap_gender"] = float(max(rates) - min(rates)) if len(rates) == 2 else np.nan
    rc = test["race"].astype(str).values
    rr = [pred[rc == v].mean() for v in pd.unique(rc) if (rc == v).sum() >= 100]
    out["dp_gap_race"] = float(max(rr) - min(rr)) if len(rr) > 1 else np.nan
    return out

# quick self-check of the torch-free metrics on real data (should give shape ~1, trend_err ~0, c2st ~0.5)
_a, _b = train_df.sample(frac=0.5, random_state=0), train_df.drop(train_df.sample(frac=0.5, random_state=0).index)
print("sanity (real vs real): shape %.3f | trend_err %.3f | c2st %.3f" % (col_shape(_a, _b), 1 - trend(_a, _b), c2st(_a, _b, n=2000)))

# In[ ]:


def min_dist(A, B, chunk=1024):
    """Gower distance from each row of A to its closest row of B (numeric: range-scaled L1, categorical: mismatch)."""
    An = torch.tensor(prep.raw_num01(A), device=DEV); Bn = torch.tensor(prep.raw_num01(B), device=DEV)
    Ac = torch.tensor(prep.codes(A)[0], device=DEV); Bc = torch.tensor(prep.codes(B)[0], device=DEV)
    offs = torch.tensor(np.r_[0, np.cumsum(prep.cards)[:-1]], device=DEV)
    W = int(sum(prep.cards)); dt = torch.float16 if DEV == "cuda" else torch.float32
    def onehot(c):
        o = torch.zeros(c.shape[0], W, dtype=dt, device=DEV); o.scatter_(1, c + offs[None], 1.0); return o
    OB, out = onehot(Bc), []
    with torch.no_grad():
        for i in range(0, len(An), chunk):
            num = torch.cdist(An[i:i + chunk], Bn, p=1)
            match = (onehot(Ac[i:i + chunk]) @ OB.T).float()
            d = (num + (len(CAT) - match)) / (len(NUM) + len(CAT))
            out.append(d.min(1).values.cpu())
    return torch.cat(out).numpy()

_MU, _SD = train_df[NUM].mean().values, train_df[NUM].std().values + 1e-6
def _feat(df, top=20):
    z = ((df[NUM].values - _MU) / _SD).astype(np.float32)
    codes = prep.codes(df)[0]; oh = np.zeros((len(df), len(CAT) * top), np.float32)
    for j in range(len(CAT)):
        rows = np.where(codes[:, j] < top)[0]; oh[rows, j * top + codes[rows, j]] = 1
    return np.concatenate([z, oh], 1)

def alpha_beta(real, syn, n=5000, seed=0, steps=150):
    """Our approximation of integrated alpha-precision / beta-recall (Alaa et al., 2022) in a Deep-SVDD embedding."""
    rng = np.random.default_rng(seed)
    r = real.iloc[rng.choice(len(real), min(n, len(real)), replace=False)]; s = syn.iloc[rng.choice(len(syn), min(n, len(syn)), replace=False)]
    Xr, Xs = torch.tensor(_feat(r), device=DEV), torch.tensor(_feat(s), device=DEV)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xr.shape[1], 128, bias=False), nn.ReLU(), nn.Linear(128, 32, bias=False)).to(DEV)
    with torch.no_grad(): c = net(Xr).mean(0)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        loss = ((net(Xr) - c) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Er, Es = net(Xr), net(Xs); dr, ds = (Er - c).norm(dim=1), (Es - c).norm(dim=1)
        grid = torch.linspace(0, 1, 21, device=DEV)
        Pa = torch.stack([(ds <= torch.quantile(dr, a)).float().mean() for a in grid])
        ip = 1 - 2 * (Pa - grid).abs().mean()
        Ys = Es[torch.argsort(ds)]
        Dss = torch.cdist(Ys, Ys); Dss.fill_diagonal_(float("inf")); rad = Dss.min(1).values
        cm = torch.cummin(torch.cdist(Er, Ys) - rad[None], dim=1).values
        R = torch.stack([(cm[:, max(1, int(round(float(b) * len(Ys)))) - 1] <= 0).float().mean() for b in grid])
        ir = 1 - 2 * (R - grid).abs().mean()
    return dict(alpha_precision=float(ip), beta_recall=float(ir))

# fixed member / non-member sets used by every privacy test
_, _, unseen_te = prep.transform(test_df)
test_ok = test_df[~unseen_te].reset_index(drop=True)
n_leak = min(P["leak_n"] or len(test_ok), len(test_ok), len(train_df))
non_df = test_ok.sample(n_leak, random_state=0).reset_index(drop=True)
mem_df = train_df.sample(n_leak, random_state=0).reset_index(drop=True)
print(f"members: {len(mem_df)} | non-members: {len(non_df)} (test rows with unseen categories excluded: {int(unseen_te.sum())})")

def privacy(syn):
    s = syn.sample(min(len(syn), P["n_eval"]), random_state=0)
    ref = train_df.sample(min(len(train_df), len(test_df)), random_state=0)
    d_tr, d_te = min_dist(s, ref), min_dist(s, test_df)
    share = float((d_tr < d_te).mean() + 0.5 * (d_tr == d_te).mean())
    d_m, d_n = min_dist(mem_df, syn), min_dist(non_df, syn)
    auc = float(roc_auc_score(np.r_[np.ones(len(d_m)), np.zeros(len(d_n))], -np.r_[d_m, d_n]))
    return dict(dcr_share=share, dcr_median=float(np.median(d_tr)), dcr_mia_auc=auc)

def evaluate(name, syn):
    r = dict(model=name)
    r["shape"] = col_shape(train_df, syn); r["trend_err"] = 1 - trend(train_df, syn)
    r["c2st_auc"] = c2st(train_df, syn, n=P["n_eval"])
    r.update(alpha_beta(train_df, syn)); r.update(utility(syn, test_df)); r.update(privacy(syn))
    return r

# ## 8. Generate with our TabDiff and compare with the baselines
# The sampler's churn parameter `gamma` is chosen on the **validation** split (best shape + trend), never on the test split. All tables below compare against the real training data (fidelity), the real test data (utility) and train vs test (privacy).

# In[ ]:


def gen(model, n, steps, gamma, seed=0, bs=8192):
    set_seed(seed); xs, cs = [], []
    for i in range(0, n, bs):
        xn, xc = model.sample(min(bs, n - i), steps=steps, gamma=gamma)
        xs.append(xn.cpu().numpy()); cs.append(xc.cpu().numpy())
    return prep.inverse(np.concatenate(xs), np.concatenate(cs))

n_sel = min(len(val_df), P["n_eval"]); sel = []
for g in P["gammas"]:
    syn = gen(main, n_sel, P["steps"], g, seed=11)
    sel.append(dict(gamma=g, shape=col_shape(val_df, syn), trend=trend(val_df, syn)))
sel = pd.DataFrame(sel); sel["score"] = sel["shape"] + sel["trend"]
best_gamma = float(sel.sort_values("score", ascending=False).iloc[0]["gamma"])
SAMPLER = dict(steps=P["steps"], gamma=best_gamma)
print(sel.round(4).to_string(index=False)); print("selected sampler:", SAMPLER)

synth = {}
for seed in P["seeds"]:
    synth[f"TabDiff (ours) s{seed}"] = gen(runs[seed]["model"], len(train_df), seed=seed, **SAMPLER)
    synth[f"TabDiff (ours) s{seed}"].to_csv(f"{OUT}/synthetic_tabdiff_s{seed}_{PRESET}.csv", index=False)
for k, v in baselines.items(): synth[k] = v
print({k: v.shape for k, v in synth.items()})

# In[ ]:


rows = []
r_real = dict(model="Real train (utility upper bound)"); r_real.update(utility(train_df, test_df)); rows.append(r_real)
for name, syn in synth.items():
    t0 = time.time(); rows.append(evaluate(name, syn)); print(f"evaluated {name} in {time.time()-t0:.0f}s", flush=True)
res = pd.DataFrame(rows).set_index("model")
tab = res[res.index.str.startswith("TabDiff (ours)")]
final = [res.loc[["Real train (utility upper bound)"]]]
agg = tab.mean(numeric_only=True).to_frame().T; agg.index = [f"TabDiff (ours), mean of {len(tab)} seed(s)"]; final.append(agg)
if len(tab) > 1:
    sd = tab.std(numeric_only=True).to_frame().T; sd.index = ["  std over seeds"]; final.append(sd)
final.append(res.loc[[i for i in res.index if i in ("CTGAN", "TVAE")]])
results_main = pd.concat(final)
results_main.to_csv(f"{OUT}/results_main_{PRESET}.csv"); res.to_csv(f"{OUT}/results_per_model_{PRESET}.csv")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("Lower is better: trend_err, dp_gaps. Closer to 0.5 is better: c2st_auc, dcr_share, dcr_mia_auc. Higher is better: shape, alpha_precision, beta_recall, util_auc.")
results_main.round(4)

# In[ ]:


# fidelity / utility / privacy overview figure
names = [i for i in results_main.index if not i.startswith("  ") and not i.startswith("Real")]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for a, (col, title) in zip(ax, [("shape", "Shape (higher better)"), ("trend_err", "Trend error (lower better)"),
                                ("util_auc", "Utility: AUC on real test"), ("dcr_mia_auc", "DCR membership AUC (0.5 ideal)")]):
    vals = [results_main.loc[n, col] for n in names]
    a.bar(range(len(names)), vals, color=["#444", "#999", "#ccc"][:len(names)]); a.set_xticks(range(len(names)))
    a.set_xticklabels([n.split(",")[0].replace("TabDiff (ours)", "TabDiff\n(ours)") for n in names], fontsize=8); a.set_title(title, fontsize=10)
    if col == "dcr_mia_auc": a.axhline(0.5, ls="--", c="k", lw=1)
    if col == "util_auc": a.axhline(results_main.loc["Real train (utility upper bound)", "util_auc"], ls="--", c="k", lw=1)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/main_comparison.png", dpi=150); plt.show()

# ## 9. Ablation: noise schedules, number of sampling steps, sampler stochasticity
# Same seed, same training budget, same data; only the schedule differs. Fidelity is measured against the **validation** split.
# - **per-column (learned):** `rho_j` and `k_j` learned per column (the TabDiff design).
# - **shared (fixed):** one `rho = 7`, `k = 1` for all columns.
# Sampling steps and `gamma` are varied at inference time only.

# In[ ]:


abl, n_abl = [], min(len(val_df), P["n_eval"])
def _abl_row(arm, mdl, st, g):
    syn = gen(mdl, n_abl, st, g, seed=1)
    return dict(arm=arm, steps=st, gamma=g, shape=col_shape(val_df, syn), trend_err=1 - trend(val_df, syn), c2st_auc=c2st(val_df, syn, n=n_abl))
for arm, mdl in [("per-column (learned)", main), ("shared (fixed)", shared_model)]:
    for st in P["abl_steps"]:
        abl.append(_abl_row(arm, mdl, st, SAMPLER["gamma"])); print(arm, st, "done", flush=True)
for g in P["gammas"]:
    abl.append(_abl_row("per-column (learned), gamma sweep", main, SAMPLER["steps"], g))
abl = pd.DataFrame(abl); abl.to_csv(f"{OUT}/ablation_{PRESET}.csv", index=False)
print(abl.round(4).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a, col in zip(ax, ["shape", "trend_err", "c2st_auc"]):
    for arm, m in [("per-column (learned)", "o-"), ("shared (fixed)", "s--")]:
        d = abl[abl.arm == arm]; a.plot(d.steps, d[col], m, label=arm)
    a.set_xlabel("sampling steps"); a.set_title(col); a.set_xscale("log")
ax[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/figures/ablation_schedule_steps.png", dpi=150); plt.show()

# ## 10. Extension (proposal + Direction 1): classifier-free-guidance imputation and membership leakage
# **Task.** Hide the target `readmitted` of real patients, give the model all the other 36 columns, and let it impute the target. Guidance weight `w` (the "omega" of the report) trades off conditional vs unconditional predictions: `(1 + w) log p_cond - w log p_uncond`.
# 1. **Imputation quality** = AUC of the imputed probability against the true label on held-out real patients (proposal extension: missing-value imputation with CFG).
# 2. **Direction 1 question.** Is the imputation *better on patients the model was trained on* (members) than on new patients (non-members)? If yes, imputation leaks membership even though the synthetic data themselves do not (section 8, DCR share near 0.5).
# - Membership attack score = fraction of the K imputations that equal the true label.
# - Members: a random subset of the training split. Non-members: test rows (unseen categories excluded). Same sizes.
# - Confidence intervals are bootstrap percentiles over rows.

# In[ ]:


def impute_p(model, ymodel, xn, xc, w, K, steps):
    out, rows = [], max(1, 8192 // K)
    with torch.no_grad():
        for i in range(0, len(xn), rows):
            a = torch.tensor(xn[i:i + rows], device=DEV).repeat_interleave(K, 0)
            b = torch.tensor(xc[i:i + rows], device=DEV).repeat_interleave(K, 0)
            y = model.impute(a, b, YCOL, steps=steps, w=w, ymodel=ymodel)
            out.append((y == 1).float().view(-1, K).mean(1).cpu())
    return torch.cat(out).numpy()

def leak_metrics(pm, ym, pn, yn, nboot, seed=0):
    sm, sn = np.where(ym == 1, pm, 1 - pm), np.where(yn == 1, pn, 1 - pn)
    def stats(i, j):
        am, an = roc_auc_score(ym[i], pm[i]), roc_auc_score(yn[j], pn[j])
        mia = roc_auc_score(np.r_[np.ones(len(i)), np.zeros(len(j))], np.r_[sm[i], sn[j]])
        return am, an, am - an, mia
    full = stats(np.arange(len(pm)), np.arange(len(pn)))
    rng = np.random.default_rng(seed)
    bs = np.array([stats(rng.integers(0, len(pm), len(pm)), rng.integers(0, len(pn), len(pn))) for _ in range(nboot)])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(sm)), np.zeros(len(sn))], np.r_[sm, sn])
    return dict(auc_member=full[0], auc_nonmember=full[1], gap=full[2], gap_lo=lo[2], gap_hi=hi[2],
                mia_auc=full[3], mia_lo=lo[3], mia_hi=hi[3], tpr_at_1pct_fpr=float(tpr[fpr <= 0.01].max()))

def leak_sweep(model, ymodel, mem, non, omegas, K, steps, nboot, tag=""):
    xm, cm, _ = prep.transform(mem); xnn, cnn, _ = prep.transform(non)
    ym, yn = mem[TARGET].astype(int).values, non[TARGET].astype(int).values
    rows = []
    for w in omegas:
        t0 = time.time()
        pm = impute_p(model, ymodel, xm, cm, w, K, steps); pn = impute_p(model, ymodel, xnn, cnn, w, K, steps)
        r = dict(tag=tag, omega=w); r.update(leak_metrics(pm, ym, pn, yn, nboot)); rows.append(r)
        print(f"{tag} omega={w}: AUC members {r['auc_member']:.3f} | non-members {r['auc_nonmember']:.3f} | MIA {r['mia_auc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)

leak_all = []
for seed in P["seeds"]:
    d = leak_sweep(runs[seed]["model"], runs[seed]["ymodel"], mem_df, non_df, P["omegas"], P["K"], P["steps"], P["nboot"], tag=f"seed{seed}")
    d["seed"] = seed; leak_all.append(d)
leak_all = pd.concat(leak_all, ignore_index=True)
leak_all.to_csv(f"{OUT}/leak_cfg_{PRESET}.csv", index=False)
leak_sum = leak_all.groupby("omega").mean(numeric_only=True).drop(columns=["seed"])
print("\nMean over seeds:"); leak_sum.round(4)

# ## 11. Where does the leak come from? Reference attacks and training length
# Three reference points so the CFG result can be judged:
# - **DCR membership attack** on our synthetic data (section 8): does the *generated table* leak membership?
# - **Tabular classifiers** trained on the same real training data (default and deliberately over-fitted gradient boosting), attacked with the confidence assigned to the true label. These show how much leakage is normal for a plain supervised model.
# - **Training length:** EMA checkpoints at fractions of training, to see whether the gap grows as the model trains longer.

# In[ ]:


def tab_attack(max_depth, max_iter, leaf):
    clf = HistGradientBoostingClassifier(max_depth=max_depth, max_iter=max_iter, max_leaf_nodes=leaf, learning_rate=0.1,
                                         early_stopping=False, random_state=0).fit(prep.ordinal(train_df)[FEATS], train_df[TARGET].astype(int))
    def score(df):
        p = clf.predict_proba(prep.ordinal(df)[FEATS])[:, 1]; y = df[TARGET].astype(int).values
        return np.where(y == 1, p, 1 - p), p, y
    sm, pm, ym = score(mem_df); sn, pn, yn = score(non_df)
    return dict(auc_member=roc_auc_score(ym, pm), auc_nonmember=roc_auc_score(yn, pn),
                mia_auc=roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sn))], np.r_[sm, sn]))
ref_att = pd.DataFrame({"tabular default (depth 6)": tab_attack(6, 100, 31),
                        "tabular over-fitted (deep)": tab_attack(None, 400, 255)}).T
print(ref_att.round(4))

# training-length analysis (first seed, EMA snapshots), CFG imputation at a few guidance weights
len_rows = []
snaps = runs[main_seed]["snaps"]
for frac in sorted(snaps):
    m = build("per_column").to(DEV).eval(); m.load_state_dict(snaps[frac]); m.amp = AMP
    d = leak_sweep(m, runs[main_seed]["ymodel"], mem_df, non_df, P["omegas_len"], max(3, P["K"] // 2), P["steps"], max(20, P["nboot"] // 2), tag=f"{int(frac*100)}% of training")
    d["frac"] = frac; len_rows.append(d)
len_df = pd.concat(len_rows, ignore_index=True) if len_rows else pd.DataFrame()
len_df.to_csv(f"{OUT}/leak_training_length_{PRESET}.csv", index=False)

# In[ ]:


# Figures for the Direction 1 extension
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
d = leak_sum.reset_index()
ax[0].plot(d.omega, d.auc_member, "o-", label="members (training patients)"); ax[0].plot(d.omega, d.auc_nonmember, "s--", label="non-members (new patients)")
ax[0].set_xlabel("guidance weight w"); ax[0].set_ylabel("imputation AUC"); ax[0].set_title("Imputation quality"); ax[0].legend(fontsize=8)
ax[1].plot(d.omega, d.mia_auc, "o-", c="C3"); ax[1].fill_between(d.omega, d.mia_lo, d.mia_hi, alpha=0.2, color="C3")
ax[1].axhline(0.5, ls="--", c="k", lw=1); ax[1].set_xlabel("guidance weight w"); ax[1].set_title("Membership-attack AUC (CFG imputation)")
labels = ["DCR on our\nsynthetic data", "tabular\ndefault", "tabular\nover-fitted", "CFG imputation\n(w=0)", f"CFG imputation\n(w={leak_sum.index.max():g})"]
mn = [n for n in results_main.index if n.startswith("TabDiff")][0]
vals = [results_main.loc[mn, "dcr_mia_auc"], ref_att.loc["tabular default (depth 6)", "mia_auc"], ref_att.loc["tabular over-fitted (deep)", "mia_auc"],
        leak_sum.loc[leak_sum.index.min(), "mia_auc"], leak_sum.loc[leak_sum.index.max(), "mia_auc"]]
ax[2].bar(range(5), vals, color=["#bbb", "#999", "#777", "#444", "#222"]); ax[2].axhline(0.5, ls="--", c="k", lw=1)
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(labels, fontsize=7); ax[2].set_ylim(0.45, max(vals) + 0.05); ax[2].set_title("Leakage channels (MIA AUC)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/direction1_leak.png", dpi=150); plt.show()

if len(len_df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for w in sorted(len_df.omega.unique()):
        s = len_df[len_df.omega == w]
        ax[0].plot(s.frac * 100, s.mia_auc, "o-", label=f"w={w:g}"); ax[1].plot(s.frac * 100, s.gap, "o-", label=f"w={w:g}")
    ax[0].set_title("Membership AUC vs training progress"); ax[1].set_title("Member minus non-member AUC")
    for a in ax: a.set_xlabel("% of training"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/direction1_training_length.png", dpi=150); plt.show()

# ## 12. Comparison with the official-code run from Direction 1
# The Direction 1 report used the **official** TabDiff code (8,000 epochs, 3 seeds, 20,354 members and non-members, 20 imputations per row). The numbers below are copied from that report's summary so the two implementations can be compared side by side; our run uses the preset's smaller budget (see the settings printed above), so differences in absolute values are expected and should be discussed in the report, not hidden.

# In[ ]:


OFFICIAL_D1 = {   # from DIRECTION1_RESULTS.md (official TabDiff code); approximate values as stated in its summary
    "imputation AUC, members": 0.97, "imputation AUC, non-members": 0.63,
    "MIA AUC, CFG imputation (w=0)": 0.70, "MIA AUC, DCR on synthetic data": 0.51,
    "MIA AUC, tabular default": 0.52, "MIA AUC, tabular over-fitted": 0.61,
}
w0, wmax = leak_sum.index.min(), leak_sum.index.max()
ours = {"imputation AUC, members": leak_sum.loc[w0, "auc_member"], "imputation AUC, non-members": leak_sum.loc[w0, "auc_nonmember"],
        "MIA AUC, CFG imputation (w=0)": leak_sum.loc[w0, "mia_auc"], "MIA AUC, DCR on synthetic data": results_main.loc[mn, "dcr_mia_auc"],
        "MIA AUC, tabular default": ref_att.loc["tabular default (depth 6)", "mia_auc"], "MIA AUC, tabular over-fitted": ref_att.loc["tabular over-fitted (deep)", "mia_auc"]}
cmp_df = pd.DataFrame({"official code (Direction 1)": OFFICIAL_D1, f"ours ({PRESET})": ours}).round(3)
cmp_df.to_csv(f"{OUT}/comparison_with_official_{PRESET}.csv"); cmp_df

# ## 13. Summary files and honest scope notes
# Everything is written to `tabdiff_outputs/`: `results_main_*.csv`, `ablation_*.csv`, `leak_cfg_*.csv`, `leak_training_length_*.csv`, `comparison_with_official_*.csv`, `figures/*.png`, processed data and synthetic tables. Run the final report numbers from `PRESET = "FULL"`.
# 
# **Own work vs external code (for the report):** the data processing, split, TabDiff model, training loop, samplers, CFG imputation, all metrics, ablations and the leakage analysis were written by us from the paper. External: `ctgan` (CTGAN, TVAE), PyTorch, scikit-learn, SciPy, pandas. The official TabDiff repository was not used.
# 
# **Deviations to state in the report**
# 1. The proposal planned to run the official TabDiff code as the generative model; this submission uses our own implementation instead (and keeps the Direction 1 official-code numbers only as a reference).
# 2. Training budget is far below the paper's 8,000 epochs; compare with the paper's numbers only qualitatively.
# 3. The learned categorical schedule uses our own score-function estimator, and the numeric/categorical loss weighting follows the paper's description, not its code. Alpha-precision/beta-recall are our approximation of the published metric.
# 4. Tree-based evaluators use ordinal-coded categoricals.
# 5. One medical dataset (UCI Diabetes 130-US Hospitals, from the UCI repository; confirm and cite its licence in the report).

# In[ ]:


import shutil
import os

file= f"tabdiff_output_{PRESET}.zip"

shutil.make_archive(
    f"TabDiff_output_{PRESET}",
    "zip",
    OUT
)

print("File saved successfully.")
print(os.path.abspath(file))

# In[ ]:




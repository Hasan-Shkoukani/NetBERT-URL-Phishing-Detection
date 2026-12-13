#!/usr/bin/env python3
"""NetBERT-URL: URL-text benchmark on PhiUSIIL (Hasan Shukukani, 20255293). Run: python run_phiusil.py"""
import os, sys, re, io, json, time, math, glob, gc, random, shutil, platform, subprocess, warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Windows / Microsoft-Store-Python workaround ------------------------------------------------
# transformers' optional "kernels" add-on calls platform.libc_ver(), which raises OSError on Store Python.
# We do not use hub kernels, so make libc_ver fail-safe and turn kernelize() into a no-op.
import platform as _platform
_orig_libc_ver = _platform.libc_ver
def _safe_libc_ver(*a, **k):
    try: return _orig_libc_ver(*a, **k)
    except Exception: return ("", "")
_platform.libc_ver = _safe_libc_ver

import argparse
ap = argparse.ArgumentParser(description="NetBERT-URL URL-text benchmark on PhiUSIIL (leakage-safe domain split, 5 seeds).")
ap.add_argument("--out-dir", default="phiusil_results", help="where results are written")
ap.add_argument("--data-dir", default="data", help="folder holding (or receiving) the PhiUSIIL csv")
ap.add_argument("--quick", action="store_true", help="smoke test: 2000 URLs, 1 seed, 1 epoch")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2025, 3407, 2026])
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=128, help="training batch size (lower it if GPU memory is small)")
ap.add_argument("--maxlen", type=int, default=96)
ap.add_argument("--allow-cpu", action="store_true", help="run even if no CUDA GPU is found (very slow)")
ARGS = ap.parse_args()
QUICK_TEST   = ARGS.quick
SEEDS        = ARGS.seeds
SPLIT_SEED   = 42                         # fixed domain split for every model
SPLIT_FRAC   = (0.70, 0.15, 0.15)         # train / val / test by registered domain
MODEL_NAME   = "distilbert-base-uncased"
MAXLEN       = ARGS.maxlen
BATCH        = ARGS.batch
EPOCHS       = ARGS.epochs
LR           = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
DROPOUT      = 0.2
FPR_TARGET   = 0.005
LAT_N        = 300                        # URLs for batch-1 latency
THR_BATCH    = 256                        # batch size for throughput
if QUICK_TEST:
    SEEDS, EPOCHS = [42], 1

OUT = os.path.abspath(ARGS.out_dir)
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/preds", exist_ok=True)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True); print(r.stdout[-1500:], r.stderr[-1500:]); return r.returncode

try:
    import tldextract
except Exception:
    tldextract = None; print("tldextract not installed: falling back to the last two labels as registered domain (pip install tldextract recommended)")

import numpy as np, pandas as pd, psutil
from scipy import stats
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score, roc_auc_score,
                             average_precision_score, roc_curve, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
try:   # make the kernels_mode setter a no-op, so model.train()/eval() can never reach the kernels code
    import transformers as _tf
    if hasattr(_tf.PreTrainedModel, "kernels_mode"):
        _tf.PreTrainedModel.kernels_mode = property(lambda self: None, lambda self, v: None)
except Exception as _e: print("kernels patch skipped:", _e)
for _modname in ("transformers.integrations.hub_kernels", "transformers.modeling_utils"):
    try:
        _m = __import__(_modname, fromlist=["x"])
        if hasattr(_m, "kernelize"): _m.kernelize = lambda *a, **k: None
    except Exception: pass
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("run_phiusil.py v3 (kernels-safe)"); print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
if DEV == "cpu" and not ARGS.allow_cpu:
    sys.exit("No CUDA GPU visible to PyTorch (installed torch: %s, built for CUDA: %s). Install the CUDA build, e.g.\n"
             "  pip uninstall -y torch && pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
             "then check: python -c \"import torch; print(torch.cuda.is_available())\"  (use --allow-cpu to override)" % (torch.__version__, torch.version.cuda))


def find_csv():
    for pat in [f"{ARGS.data_dir}/**/PhiUSIIL*.csv", f"{ARGS.data_dir}/**/*phiusiil*.csv", "./PhiUSIIL*.csv"]:
        hits = glob.glob(pat, recursive=True)
        if hits: return hits[0]
    return None

path = find_csv()
if path is None:                                   # official UCI source (CC BY 4.0), needs Internet = On
    os.makedirs(ARGS.data_dir, exist_ok=True)
    import urllib.request, zipfile
    url = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
    zp = os.path.join(ARGS.data_dir, "phiusiil.zip"); urllib.request.urlretrieve(url, zp); zipfile.ZipFile(zp).extractall(ARGS.data_dir)
    path = find_csv()
assert path, "PhiUSIIL csv not found: allow internet access, or download it from https://archive.ics.uci.edu/dataset/967 and put it in --data-dir"
hdr = list(pd.read_csv(path, nrows=0).columns)
label_col = next((c for c in hdr if c.strip().lower() in ("label", "class")), hdr[-1])     # PhiUSIIL: 'label'
url_col = next(c for c in hdr if c.strip().lower() == "url")
raw = pd.read_csv(path, usecols=[url_col, label_col]).rename(columns={url_col: "url", label_col: "label"})
print(path, raw.shape, list(raw.columns))
# PhiUSIIL: label 1 = legitimate, 0 = phishing  ->  we use y = 1 for phishing
assert set(raw["label"].unique()) <= {0, 1}
raw["y"] = (1 - raw["label"]).astype(int)
if QUICK_TEST: raw = raw.sample(2000, random_state=0).reset_index(drop=True)
n0 = len(raw)


df = raw.dropna(subset=["url"]).copy()
df["url"] = df["url"].astype(str).str.strip()
df = df[df["url"].str.len() > 3]
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)           # exact duplicate URLs
conflict = df.assign(k=df["url"].str.lower()).groupby("k")["y"].nunique()
df = df[~df["url"].str.lower().isin(conflict[conflict > 1].index)].reset_index(drop=True)   # same URL with both labels

def host_of(u):
    h = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u).split("/")[0].split("?")[0].split("#")[0]
    h = h.split("@")[-1].split(":")[0].lower()
    return h
_ext = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None) if tldextract else None   # bundled suffix list, offline
def reg_domain(u):
    h = host_of(u)
    if _ext is not None:
        e = _ext(h)
        if e.domain and e.suffix: return f"{e.domain}.{e.suffix}"
    return ".".join(h.split(".")[-2:]) if "." in h else h
df["reg"] = df["url"].map(reg_domain)

rng = np.random.RandomState(SPLIT_SEED)
groups = df["reg"].unique(); rng.shuffle(groups)
size = df.groupby("reg").size()
cum = np.cumsum(size.reindex(groups).values) / len(df)
split_of = {g: ("train" if c <= SPLIT_FRAC[0] else "val" if c <= SPLIT_FRAC[0] + SPLIT_FRAC[1] else "test") for g, c in zip(groups, cum)}
df["split"] = df["reg"].map(split_of)
tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
# leakage audit: zero registered-domain overlap
assert not (set(tr.reg) & set(va.reg)) and not (set(tr.reg) & set(te.reg)) and not (set(va.reg) & set(te.reg))
stats_rows = [dict(split=n, n=len(d), phishing=int(d.y.sum()), legit=int((1 - d.y).sum()), registered_domains=d.reg.nunique()) for n, d in [("train", tr), ("val", va), ("test", te)]]
stats_df = pd.DataFrame(stats_rows); stats_df.to_csv(f"{OUT}/dataset_stats.csv", index=False)
print(f"rows loaded {n0}, after cleaning {len(df)} (exact duplicates / conflicting labels removed: {n0 - len(df)})")
print(stats_df.to_string(index=False)); print("domain overlap between splits: 0 (asserted)")
ytr, yva, yte = tr.y.values, va.y.values, te.y.values


def pick_threshold(y, p, fpr_target=FPR_TARGET):
    """Highest-F1 threshold on validation among those with FPR <= target (fallback: best F1)."""
    ths = np.unique(np.quantile(p, np.linspace(0, 1, 1001)))
    neg = max((y == 0).sum(), 1); best = None; best_any = (0.5, -1)
    for t in ths:
        pr = p >= t; f = f1_score(y, pr, zero_division=0); fpr = ((pr == 1) & (y == 0)).sum() / neg
        if f > best_any[1]: best_any = (t, f)
        if fpr <= fpr_target and (best is None or f > best[1]): best = (t, f)
    return (best[0], True) if best else (best_any[0], False)

def metrics(y, p, t):
    pr = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, pr) * 100, prec=precision_score(y, pr, zero_division=0) * 100, rec=recall_score(y, pr, zero_division=0) * 100,
                f1=f1_score(y, pr, zero_division=0) * 100, fpr=fp / max(fp + tn, 1) * 100, fnr=fn / max(fn + tp, 1) * 100,
                auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

RESULTS = []       # one dict per (model, seed)
PREDS = {}
def record(model, seed, pv, pt, extra):
    thr, ok = pick_threshold(yva, pv)
    m = metrics(yte, pt, thr); m.update(model=model, seed=seed, threshold=float(thr), fpr_constraint_met_on_val=bool(ok), **extra)
    RESULTS.append(m); PREDS[(model, seed)] = pt
    np.savez_compressed(f"{OUT}/preds/{model}__{seed}.npz", pv=pv, pt=pt)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/runs.csv", index=False)
    print(f"{model:>16} seed {seed}: F1 {m['f1']:.2f}  FPR {m['fpr']:.3f}  recall {m['rec']:.2f}  AUC {m['auc']:.4f}")


SUSP_TLD = set("zip mov xyz top tk ml ga cf gq click link work support country kim science party review icu".split())
def lex(u):
    h = host_of(u); path = u.split("://", 1)[-1][len(h):] if "://" in u else u[len(h):]
    n = max(len(u), 1); labels = h.split(".")
    cnt = {c: u.count(c) for c in "-_.@?=&%/#"}
    ent = -sum((u.count(c) / n) * math.log2(u.count(c) / n) for c in set(u))
    return [len(u), len(h), len(path), len(labels), max(len(l) for l in labels), cnt["-"], cnt["_"], cnt["."], cnt["@"], cnt["?"], cnt["="], cnt["&"], cnt["%"], cnt["/"], cnt["#"],
            sum(c.isdigit() for c in u) / n, sum(c.isalpha() for c in u) / n, sum(c.isupper() for c in u) / n, ent,
            int(u.lower().startswith("https")), int(bool(re.fullmatch(r"[\d.]+", h))), int(labels[-1] in SUSP_TLD), int("xn--" in h),
            sum(k in u.lower() for k in ("login", "verify", "secure", "account", "update", "bank", "signin", "confirm"))]
Xtr_l, Xva_l, Xte_l = (np.array([lex(u) for u in d.url], dtype=float) for d in (tr, va, te))

for s in SEEDS:
    t0 = time.time(); rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=s).fit(Xtr_l, ytr); tt = time.time() - t0
    record("RF_lexical", s, rf.predict_proba(Xva_l)[:, 1], rf.predict_proba(Xte_l)[:, 1], dict(train_s=tt, epochs_to_best=np.nan, size_mb=np.nan))

tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=30000, lowercase=True, sublinear_tf=True, dtype=np.float32)
Xtr_t = tf.fit_transform(tr.url); Xva_t, Xte_t = tf.transform(va.url), tf.transform(te.url)
for s in SEEDS:
    t0 = time.time(); rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=s, min_samples_leaf=2).fit(Xtr_t, ytr); tt = time.time() - t0
    record("RF_charTFIDF", s, rf.predict_proba(Xva_t)[:, 1], rf.predict_proba(Xte_t)[:, 1], dict(train_s=tt, epochs_to_best=np.nan, size_mb=np.nan))
del Xtr_t, Xva_t, Xte_t; gc.collect()


tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def encode(urls):
    e = tok(list(urls), truncation=True, max_length=MAXLEN, padding=False)
    return e["input_ids"]
ids_tr, ids_va, ids_te = encode(tr.url), encode(va.url), encode(te.url)
print("tokenised; share of URLs truncated at", MAXLEN, "tokens:", round(float(np.mean([len(x) >= MAXLEN for x in ids_te])) * 100, 2), "%")

class DS(Dataset):
    def __init__(s, ids, y): s.ids, s.y = ids, y
    def __len__(s): return len(s.ids)
    def __getitem__(s, i): return s.ids[i], s.y[i]
def collate(b):
    L = max(len(x[0]) for x in b); ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(b), L), dtype=torch.long)
    for i, (x, _) in enumerate(b): ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    return ids, att, torch.tensor([x[1] for x in b], dtype=torch.float)

class UrlBert(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = AutoModel.from_pretrained(MODEL_NAME); s.drop = nn.Dropout(DROPOUT); s.head = nn.Linear(768, 1)
    def forward(s, ids, att):
        h = s.enc(input_ids=ids, attention_mask=att).last_hidden_state[:, 0]
        return s.head(s.drop(h)).squeeze(-1)

@torch.no_grad()
def predict(model, ids_list, bs=512):
    model.eval(); out = []
    order = np.argsort([len(x) for x in ids_list]);
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; ids, att, _ = collate([(ids_list[j], 0) for j in idx])
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            out.append(torch.sigmoid(model(ids.to(DEV), att.to(DEV)).float()).cpu().numpy())
    p = np.concatenate(out); res = np.empty_like(p); res[order] = p; return res

def train_bert(seed):
    seed_all(seed); model = UrlBert().to(DEV)
    dl = DataLoader(DS(ids_tr, ytr), batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=0, drop_last=False)
    nd = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": WEIGHT_DECAY},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=LR); total = EPOCHS * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO * total), total)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda"); lossf = nn.BCEWithLogitsLoss()
    best = (-1, None, 0); curve = []; t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train(); run = 0.0
        for ids, att, y in dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                loss = lossf(model(ids.to(DEV), att.to(DEV)).float(), y.to(DEV))
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); run += loss.item()
        pv = predict(model, ids_va); f1v = f1_score(yva, pv >= 0.5)
        curve.append(dict(seed=seed, epoch=ep, train_loss=run / len(dl), val_f1=f1v, elapsed_s=time.time() - t0))
        print(f"  seed {seed} epoch {ep}: loss {run / len(dl):.4f}  val F1 {f1v * 100:.2f}  ({time.time() - t0:.0f}s)")
        if f1v > best[0]: best = (f1v, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1]); return model, best[2], time.time() - t0, curve

CURVES = []; BERT_MODELS = {}
for s in SEEDS:
    model, best_ep, tt, curve = train_bert(s); CURVES += curve
    pv, pt = predict(model, ids_va), predict(model, ids_te)
    size = sum(p.numel() for p in model.parameters()) * 4 / 2**20
    record("DistilBERT_URL", s, pv, pt, dict(train_s=tt, epochs_to_best=best_ep, size_mb=size))
    if s == SEEDS[0]: BERT_MODELS[s] = model
    else: del model
    gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(CURVES).to_csv(f"{OUT}/training_curves.csv", index=False)


def bench(model, dev):
    model = model.to(dev).eval(); urls = list(te.url.sample(min(LAT_N, len(te)), random_state=0))
    for u in urls[:20]:                                  # warm-up
        e = tok(u, truncation=True, max_length=MAXLEN, return_tensors="pt")
        with torch.no_grad(): model(e["input_ids"].to(dev), e["attention_mask"].to(dev))
    ts = []
    for u in urls:                                       # tokenisation + forward, batch size 1
        t0 = time.perf_counter(); e = tok(u, truncation=True, max_length=MAXLEN, return_tensors="pt")
        with torch.no_grad(): o = model(e["input_ids"].to(dev), e["attention_mask"].to(dev))
        if dev == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    big = list(te.url.sample(min(4096, len(te)), random_state=1)); t0 = time.perf_counter()
    for i in range(0, len(big), THR_BATCH):
        e = tok(big[i:i + THR_BATCH], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            model(e["input_ids"].to(dev), e["attention_mask"].to(dev))
    if dev == "cuda": torch.cuda.synchronize()
    thr = len(big) / (time.perf_counter() - t0)
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else np.nan
    return dict(device=dev, p50_ms=float(np.median(ts)), mean_ms=float(ts.mean()), p95_ms=float(np.percentile(ts, 95)), urls_per_s=float(thr), kurls_per_s=float(thr / 1000), peak_gpu_mem_mb=float(mem))

m0 = BERT_MODELS[SEEDS[0]]; lat = []
if DEV == "cuda": lat.append(bench(m0, "cuda"))
lat.append(bench(m0.to("cpu"), "cpu")); m0.to(DEV)
lat_df = pd.DataFrame(lat); lat_df["peak_ram_mb"] = psutil.Process().memory_info().rss / 2**20
lat_df.to_csv(f"{OUT}/latency.csv", index=False); print(lat_df.to_string(index=False))


res = pd.DataFrame(RESULTS); res.to_csv(f"{OUT}/runs.csv", index=False)
def ci95(x):
    x = np.asarray(x, float); n = len(x)
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n) if n > 1 else np.nan
rows = []
for m, g in res.groupby("model", sort=False):
    r = dict(model=m, n_seeds=len(g))
    for k in ["f1", "fpr", "rec", "prec", "acc", "auc", "pr_auc", "train_s", "epochs_to_best", "size_mb"]:
        r[k + "_mean"] = g[k].mean(); r[k + "_std"] = g[k].std(ddof=1) if len(g) > 1 else np.nan
        if k in ("f1", "fpr"): r[k + "_ci95"] = ci95(g[k])
    rows.append(r)
summary = pd.DataFrame(rows); summary.to_csv(f"{OUT}/summary.csv", index=False)
print(summary[["model", "n_seeds", "f1_mean", "f1_std", "fpr_mean", "fpr_std", "rec_mean", "auc_mean"]].round(3).to_string(index=False))

# McNemar (exact) DistilBERT vs each baseline, per seed
mc = []
for s in SEEDS:
    a = (PREDS[("DistilBERT_URL", s)] >= res[(res.model == "DistilBERT_URL") & (res.seed == s)].threshold.iloc[0])
    for b in ["RF_lexical", "RF_charTFIDF"]:
        bb = (PREDS[(b, s)] >= res[(res.model == b) & (res.seed == s)].threshold.iloc[0]); ca, cb = (a == yte) & (bb != yte), (a != yte) & (bb == yte)
        n10, n01 = int(ca.sum()), int(cb.sum()); p = stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        mc.append(dict(seed=s, baseline=b, bert_only_right=n10, baseline_only_right=n01, p_value=p))
pd.DataFrame(mc).to_csv(f"{OUT}/mcnemar.csv", index=False)

# KPI report (computed from the measured numbers, not asserted)
bert = summary[summary.model == "DistilBERT_URL"].iloc[0]; lat_gpu = lat_df.iloc[0]; lat_cpu = lat_df.iloc[-1]
kpi = pd.DataFrame([
    dict(KPI="F1 > 98.5 %", measured=f"{bert.f1_mean:.2f} +- {bert.f1_std:.2f}", met=bool(bert.f1_mean > 98.5)),
    dict(KPI="FPR < 0.5 %", measured=f"{bert.fpr_mean:.3f} +- {bert.fpr_std:.3f}", met=bool(bert.fpr_mean < 0.5)),
    dict(KPI="Inference < 10 ms/URL (p50, batch 1, model + tokenisation)", measured=f"{lat_gpu.p50_ms:.2f} ms {lat_gpu.device}; {lat_cpu.p50_ms:.2f} ms cpu", met=bool(lat_gpu.p50_ms < 10)),
    dict(KPI="Fusion gain (network metadata)", measured="not tested here: PhiUSIIL has no DNS/WHOIS/TLS fields (see Experiment 1)", met=None)])
kpi.to_csv(f"{OUT}/kpi_report.csv", index=False); print(kpi.to_string(index=False))


import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(4.2, 3.4))
for m in ["RF_lexical", "RF_charTFIDF", "DistilBERT_URL"]:
    f, t, _ = roc_curve(yte, PREDS[(m, SEEDS[0])]); plt.plot(f, t, label=m, lw=1.3)
plt.xscale("log"); plt.xlim(1e-4, 1); plt.xlabel("False-positive rate (log)"); plt.ylabel("True-positive rate"); plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{OUT}/fig_roc.png", dpi=200); plt.close()
env = dict(python=platform.python_version(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none", quick_test=QUICK_TEST,
           seeds=SEEDS, epochs=EPOCHS, batch=BATCH, maxlen=MAXLEN, lr=LR, n_train=len(tr), n_val=len(va), n_test=len(te), data=os.path.basename(path))
json.dump(env, open(f"{OUT}/environment.json", "w"), indent=1); print(env)
shutil.make_archive(OUT, "zip", OUT)
print("done: results in", OUT, "and", OUT + ".zip")

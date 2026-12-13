#!/usr/bin/env python3
"""NetBERT-URL, Experiment 1b: recall-oriented training recipes on Spotting the Hook.

Same data, same time-ordered and registered-domain-disjoint split, same architecture as Experiment 1
(DistilBERT on the domain string + gated DNS/RDAP/TLS fusion). Only the training recipe changes:
  NetBERT_focal : focal loss (gamma=2) instead of class-weighted cross-entropy
  NetBERT_mean  : masked mean pooling over tokens instead of [CLS]
  NetBERT_tuned : focal loss + mean pooling + cosine learning-rate schedule
Every model is also blended with a gradient-boosted tabular model (XGBoost) on the DNS/RDAP/TLS + lexical
features; the blend weight is chosen on the validation set only.

For every model and seed the decision threshold is chosen on the validation set only, at four operating points
(FPR <= 0.5 %, <= 1 %, <= 2 %, and maximum F1), frozen, and applied once to the test set.

Usage:  python run_improve.py --features features.pkl --out-dir improve_results
        python run_improve.py --features features.pkl --quick      # smoke test
"""
import os, sys, argparse, json, time, gc, random, platform, shutil, warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--features", default="features.pkl", help="features.pkl produced by run_experiments.py (Spotting the Hook)")
ap.add_argument("--out-dir", default="improve_results")
ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 1 epoch, 20k training rows")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--maxlen", type=int, default=32)
ap.add_argument("--variants", nargs="*", default=["NetBERT_focal", "NetBERT_mean", "NetBERT_tuned"])
ap.add_argument("--allow-cpu", action="store_true")
ARGS = ap.parse_args()
print("run_improve.py v1")

# --- Windows / Store-Python workaround (transformers 'kernels' add-on) ---
import platform as _platform
_o = _platform.libc_ver
def _safe(*a, **k):
    try: return _o(*a, **k)
    except Exception: return ("", "")
_platform.libc_ver = _safe

import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_auc_score, confusion_matrix
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
try:
    import transformers as _tf
    if hasattr(_tf.PreTrainedModel, "kernels_mode"):
        _tf.PreTrainedModel.kernels_mode = property(lambda self: None, lambda self, v: None)
except Exception: pass

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
if DEV == "cpu" and not ARGS.allow_cpu:
    sys.exit("No CUDA GPU visible to PyTorch. Use a GPU runtime (or --allow-cpu, very slow).")

SPLIT_SEED, MOD_DROP_P, LR_ENC, LR_HEAD = 42, 0.3, 2e-5, 1e-3
QUICK = ARGS.quick
SEEDS = [0] if QUICK else ARGS.seeds
EPOCHS = 1 if QUICK else ARGS.epochs
BATCH, MAXLEN = ARGS.batch, ARGS.maxlen
DISTIL = "distilbert-base-uncased"
BASE = os.path.abspath(ARGS.out_dir + ("_quick" if QUICK else ""))
for d in [BASE, f"{BASE}/preds"]: os.makedirs(d, exist_ok=True)

GROUPS = {
    "lex":  ["lex_len","lex_dots","lex_hyph","lex_digit_ratio","lex_entropy","lex_sub_labels","lex_ip_like","lex_punycode","lex_susp_tld","lex_max_label","lex_vowel_ratio"],
    "dns":  ["dns_nA","dns_nAAAA","dns_cname","dns_nMX","dns_nNS","dns_nTXT","dns_spf","dns_ttlA","dns_ttl_max","dns_sec_A","dns_has_dnskey","dns_zone_selfsign","dns_soa_minttl","dns_soa_refresh","dns_soa_expire","dns_no_ips","dns_depth_below_zone","ip_n","ip_n_asn","ip_n_country","ip_rtt_mean","ip_frac_alive","ip_net_age_min"],
    "rdap": ["rdap_age","rdap_to_expiry","rdap_span","rdap_since_change","rdap_n_status","rdap_n_ns","rdap_has_registrar","rdap_privacy","rdap_dnssec","rdap_is_subdomain_owner"],
    "tls":  ["tls_v13","tls_n_certs","tls_valid_days","tls_cert_age","tls_free_ca","tls_has_org","tls_n_san","tls_wildcard","tls_san_match","tls_n_ext"],
}
NET_GROUPS = ["dns", "rdap", "tls"]
MASK_COL = {"dns": "m_dns", "rdap": "m_rdap", "tls": "m_tls"}

# ----------------------------------------------------------------------------- data and split (identical to Experiment 1)
def make_split(df):
    rng = np.random.RandomState(SPLIT_SEED)
    df = df.copy(); df["_r"] = rng.rand(len(df))
    df["_t"] = pd.to_datetime(df["sourced_on"], errors="coerce", utc=True)
    split = pd.Series("train", index=df.index)
    for y in [0, 1]:
        idx = df[df.label == y].sort_values(["_t", "_r"]).index
        n = len(idx); split[idx[int(.7*n):int(.8*n)]] = "val"; split[idx[int(.8*n):]] = "test"
    df["split"] = split
    order = {"train": 0, "val": 1, "test": 2}
    first = df.assign(o=df.split.map(order)).groupby("reg_domain")["o"].min()
    df["split"] = df["reg_domain"].map(first).map({v: k for k, v in order.items()})
    return df.drop(columns=["_r", "_t"])

assert os.path.exists(ARGS.features), f"{ARGS.features} not found (it is produced by run_experiments.py, ~117 MB)"
df = pd.read_pickle(ARGS.features)
for m in MASK_COL.values(): df[m] = df[m].fillna(0).astype(int)
df = make_split(df)
assert df.groupby("reg_domain")["split"].nunique().max() == 1, "registered domain in two splits"
tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
if QUICK: tr = tr.sample(20000, random_state=0).reset_index(drop=True); va = va.sample(3000, random_state=0).reset_index(drop=True); te = te.sample(5000, random_state=0).reset_index(drop=True)
print({s: len(x) for s, x in zip(["train", "val", "test"], [tr, va, te])}, "test phishing share", round(te.label.mean(), 3))
yv, yt = va.label.values, te.label.values

def signed_log(x): return np.sign(x) * np.log1p(np.abs(x))
class Prep:
    def fit(self, t):
        self.mu, self.sd = {}, {}
        for g, cols in GROUPS.items():
            X = signed_log(t[cols].astype(float).values)
            self.mu[g] = np.nan_to_num(np.nanmean(X, 0)); self.sd[g] = np.nan_to_num(np.nanstd(X, 0) + 1e-6, nan=1.0)
        return self
    def group(self, d, g):
        X = (signed_log(d[GROUPS[g]].astype(float).values) - self.mu[g]) / self.sd[g]
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if g in MASK_COL: X = X * d[MASK_COL[g]].values[:, None]
        return X.astype(np.float32)
    def masks(self, d): return d[[MASK_COL[g] for g in NET_GROUPS]].values.astype(np.float32)
prep = Prep().fit(tr)
n_lex = len(GROUPS["lex"]); gdim = {g: len(GROUPS[g]) for g in NET_GROUPS}

tok = AutoTokenizer.from_pretrained(DISTIL)
class DS(Dataset):
    def __init__(self, d):
        e = tok(list(d.domain), truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="np")
        self.ids, self.att = e["input_ids"].astype(np.int64), e["attention_mask"].astype(np.int64)
        self.lex = prep.group(d, "lex"); self.net = {g: prep.group(d, g) for g in NET_GROUPS}
        self.mask = prep.masks(d); self.y = d.label.values.astype(np.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        b = dict(ids=self.ids[i], att=self.att[i], lex=self.lex[i], mask=self.mask[i], y=self.y[i])
        for g, X in self.net.items(): b["net_" + g] = X[i]
        return b
ds = {"train": DS(tr), "val": DS(va), "test": DS(te)}

# ----------------------------------------------------------------------------- model (Experiment 1 architecture + pooling option)
class NetBERT(nn.Module):
    def __init__(self, pool="cls", d=256, e=64):
        super().__init__(); self.enc = AutoModel.from_pretrained(DISTIL); H = self.enc.config.hidden_size; self.pool = pool
        self.pu = nn.Sequential(nn.Linear(H + n_lex, d), nn.GELU(), nn.Dropout(0.1))
        self.ge = nn.ModuleDict({g: nn.Sequential(nn.Linear(k, e), nn.GELU(), nn.Linear(e, e)) for g, k in gdim.items()})
        G = len(NET_GROUPS)
        self.gate = nn.Linear(d + e * G + G, d); self.Wn = nn.Linear(e * G, d, bias=False)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
    def forward(self, b, train=False):
        T = self.enc(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state
        if self.pool == "mean":
            m_ = b["att"].unsqueeze(-1).to(T.dtype); h = (T * m_).sum(1) / m_.sum(1).clamp(min=1)
        else: h = T[:, 0]
        hu = self.pu(torch.cat([h, b["lex"]], -1))
        m = b["mask"]
        if train and MOD_DROP_P > 0: m = m * (torch.rand_like(m) >= MOD_DROP_P).float()
        E = torch.cat([self.ge[g](b["net_" + g]) * m[:, i:i+1] for i, g in enumerate(NET_GROUPS)], -1)
        alpha = torch.sigmoid(self.gate(torch.cat([hu, E, m], -1)))
        return self.head(hu + alpha * self.Wn(E)).squeeze(-1)

def to_dev(b): return {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

@torch.no_grad()
def predict(model, dl):
    model.eval(); out = []
    for b in dl:
        b = to_dev(b)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            out.append(torch.sigmoid(model(b).float()).cpu().numpy())
    return np.concatenate(out)

def focal_bce(logit, y, gamma=2.0, alpha_pos=2/3):
    """Focal loss; alpha_pos = 2/3 matches the 2:1 benign:phishing ratio (phishing is the minority class)."""
    p = torch.sigmoid(logit); pt = p * y + (1 - p) * (1 - y)
    a = alpha_pos * y + (1 - alpha_pos) * (1 - y)
    return (a * (1 - pt).pow(gamma) * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).mean()

VARIANTS = {
    "NetBERT_focal": dict(loss="focal", pool="cls", sched="linear"),
    "NetBERT_mean":  dict(loss="wbce",  pool="mean", sched="linear"),
    "NetBERT_tuned": dict(loss="focal", pool="mean", sched="cosine"),
}

def train(cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = DataLoader(ds["train"], batch_size=BATCH, shuffle=True, generator=g, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds["val"], batch_size=512, num_workers=0)
    model = NetBERT(cfg["pool"]).to(DEV)
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": LR_ENC}, {"params": head_p, "lr": LR_HEAD}], weight_decay=0.01)
    steps = EPOCHS * len(dl_tr); warm = int(0.06 * steps)
    sch = (get_cosine_schedule_with_warmup if cfg["sched"] == "cosine" else get_linear_schedule_with_warmup)(opt, warm, steps)
    pos_w = torch.tensor((tr.label == 0).sum() / max((tr.label == 1).sum(), 1), device=DEV, dtype=torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    best, best_state, best_ep, t0 = -1, None, 0, time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for b in dl_tr:
            b = to_dev(b); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                logit = model(b, train=True)
            logit = logit.float()
            loss = focal_bce(logit, b["y"]) if cfg["loss"] == "focal" else F.binary_cross_entropy_with_logits(logit, b["y"], pos_weight=pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        pv = predict(model, dl_va); f = f1_score(yv, (pv >= 0.5).astype(int), zero_division=0)
        print(f"  epoch {ep}: val F1@0.5 = {f:.4f}  ({time.time()-t0:.0f}s)")
        if f > best: best, best_ep, best_state = f, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    dl_te = DataLoader(ds["test"], batch_size=512, num_workers=0)
    out = predict(model, dl_va), predict(model, dl_te), dict(train_s=time.time() - t0, epochs_to_best=best_ep)
    del model; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
    return out

# ----------------------------------------------------------------------------- tabular model + operating points
def X_of(d): return np.hstack([prep.group(d, g) for g in ["lex"] + NET_GROUPS] + [prep.masks(d)])
def fit_tabular(seed):
    try:
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
                            tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="logloss")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=seed)
    clf.fit(X_of(tr), tr.label.values)
    return clf.predict_proba(X_of(va))[:, 1], clf.predict_proba(X_of(te))[:, 1]

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sigm(z): return 1 / (1 + np.exp(-z))

def conf(y, p, t):
    pr = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    pre = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(f1=2 * pre * rec / max(pre + rec, 1e-12), fpr=fp / max(fp + tn, 1), rec=rec, prec=pre,
                acc=(tp + tn) / len(y), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def thresholds(y, p):
    ths = np.unique(np.quantile(p, np.linspace(0, 1, 1201)))
    rows = [(t, conf(y, p, t)) for t in ths]
    out = {}
    for name, cap in [("fpr0.5", 0.005), ("fpr1", 0.01), ("fpr2", 0.02)]:
        ok = [(t, r["f1"]) for t, r in rows if r["fpr"] <= cap]
        out[name] = max(ok, key=lambda x: x[1])[0] if ok else ths[-1]
    out["f1max"] = max(rows, key=lambda x: x[1]["f1"])[0]
    return out

OP_ROWS = []
def record(model, seed, pv, pt, extra=None):
    np.savez_compressed(f"{BASE}/preds/{model}__{seed}.npz", pv=pv, pt=pt)
    th = thresholds(yv, pv); auc = roc_auc_score(yt, pt)
    for name, t in th.items():
        OP_ROWS.append(dict(model=model, seed=seed, op=name, thr=float(t), auc=auc, **conf(yt, pt, t), **(extra or {})))
    r = [x for x in OP_ROWS if x["model"] == model and x["seed"] == seed]
    print("   " + "  ".join(f"{x['op']}: F1 {x['f1']*100:.2f} FPR {x['fpr']*100:.2f}" for x in r))
    pd.DataFrame(OP_ROWS).to_csv(f"{BASE}/operating_points_runs.csv", index=False)

def blend(pv_n, pt_n, pv_x, pt_x):
    """Logit blend of NetBERT-variant and XGBoost; weight chosen on validation F1 at FPR <= 1 %."""
    best = (-1, 0.5)
    for w in np.linspace(0, 1, 11):
        z = w * logit(pv_n) + (1 - w) * logit(pv_x); p = sigm(z)
        t = thresholds(yv, p)["fpr1"]; f = conf(yv, p, t)["f1"]
        if f > best[0]: best = (f, w)
    w = best[1]
    return sigm(w * logit(pv_n) + (1 - w) * logit(pv_x)), sigm(w * logit(pt_n) + (1 - w) * logit(pt_x)), w

# ----------------------------------------------------------------------------- run
for seed in SEEDS:
    pxv, pxt = fit_tabular(seed)
    record("XGB_tabular", seed, pxv, pxt)
    for name in ARGS.variants:
        if os.path.exists(f"{BASE}/preds/{name}__{seed}.npz"):
            z = np.load(f"{BASE}/preds/{name}__{seed}.npz"); pv, pt, info = z["pv"], z["pt"], {}
        else:
            print(f"== {name} seed {seed}"); pv, pt, info = train(VARIANTS[name], seed)
        record(name, seed, pv, pt, info)
        bv, bt, w = blend(pv, pt, pxv, pxt)
        record(name + "+XGB", seed, bv, bt, dict(blend_w_netbert=float(w)))

runs = pd.DataFrame(OP_ROWS); runs.to_csv(f"{BASE}/operating_points_runs.csv", index=False)
agg = runs.groupby(["model", "op"]).agg(n=("seed", "nunique"), **{f"{k}_mean": (k, "mean") for k in ["f1", "fpr", "rec", "prec", "acc", "auc"]},
                                          **{f"{k}_std": (k, "std") for k in ["f1", "fpr"]}).reset_index()
for k in ["f1", "fpr", "rec", "prec", "acc"]: agg[f"{k}_mean"] *= 100
for k in ["f1", "fpr"]: agg[f"{k}_std"] *= 100
agg.to_csv(f"{BASE}/summary_operating_points.csv", index=False)
print(agg[["model", "op", "n", "f1_mean", "f1_std", "fpr_mean", "rec_mean", "prec_mean", "auc_mean"]].round(2).to_string(index=False))
json.dump(dict(python=platform.python_version(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none",
               seeds=SEEDS, epochs=EPOCHS, batch=BATCH, maxlen=MAXLEN, variants=ARGS.variants, n_train=len(tr), n_val=len(va), n_test=len(te)),
          open(f"{BASE}/environment.json", "w"), indent=1)
shutil.make_archive(BASE, "zip", BASE)
print("done: results in", BASE, "and", BASE + ".zip")

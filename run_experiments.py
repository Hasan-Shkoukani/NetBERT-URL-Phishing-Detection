

"""NetBERT-URL: DistilBERT on the domain string + passive network metadata (DNS/IP, RDAP/WHOIS, TLS)
with availability-aware gated fusion.  Runs the full pipeline: download the Spotting the Hook corpus,
build features, time-ordered / registered-domain-disjoint split, train all models and ablations,
write result tables and figures.

Usage:  python run_experiments.py --out-dir results --data-dir data
        python run_experiments.py --quick        # small smoke test
"""
import os, sys, argparse, subprocess, warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out-dir", default="netbert_results", help="where runs, predictions, tables and figures are written")
ap.add_argument("--data-dir", default="data", help="where the Zenodo files are downloaded")
ap.add_argument("--quick", action="store_true", help="small smoke test (1 seed, 1 epoch, partial download)")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seeds for the main models")
ap.add_argument("--abl-seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for the ablations")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--maxlen", type=int, default=32, help="max WordPiece length (domain names are short)")
ap.add_argument("--roberta", action="store_true", help="also train the text-only RoBERTa-base baseline (slowest)")
ap.add_argument("--no-live-io", action="store_true", help="skip the live DNS/TLS/WHOIS timing measurement")
ap.add_argument("--live-io-n", type=int, default=100, help="domains per class for the live lookup timing")
ap.add_argument("--keep-raw", action="store_true", help="keep the raw 18 GB download after parsing")
ARGS = ap.parse_args()

QUICK_TEST   = ARGS.quick
BENIGN_RATIO = 2.0           # benign : phishing ratio after sampling
SPLIT_SEED   = 42            # fixed data split for every model
SEEDS        = ARGS.seeds
ABL_SEEDS    = ARGS.abl_seeds
EPOCHS       = ARGS.epochs
BATCH        = ARGS.batch
MAXLEN       = ARGS.maxlen
LR_ENC       = 2e-5
LR_HEAD      = 1e-3
MOD_DROP_P   = 0.3           # modality dropout probability per network group
FPR_TARGET   = 0.005         # threshold chosen on validation to keep FPR <= 0.5% when possible
RUN_ROBERTA  = ARGS.roberta
RUN_LIVE_IO  = not ARGS.no_live_io
LIVE_IO_N    = ARGS.live_io_n
DELETE_RAW_AFTER_PARSE = not ARGS.keep_raw

if QUICK_TEST:
    SEEDS, ABL_SEEDS, EPOCHS = [0], [0], 1
    RUN_ROBERTA, LIVE_IO_N = False, 15

PHISH_URL  = "https://zenodo.org/records/12518090/files/phishing.json?download=1"
BENIGN_URL = "https://zenodo.org/records/12518090/files/benign.json?download=1"
N_BENIGN_TOTAL = 432_572
EXPECTED_BYTES = {"phishing.json": 1.7e9, "benign.json": 16.4e9}

def sh(cmd):
    print("$", cmd); r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(r.stdout[-2000:], r.stderr[-2000:]); return r.returncode

BASE     = os.path.abspath(ARGS.out_dir + ("_quick" if QUICK_TEST else ""))
DATA_DIR = os.path.abspath(ARGS.data_dir)
for d in [BASE, f"{BASE}/runs", f"{BASE}/preds", f"{BASE}/figures", DATA_DIR]:
    os.makedirs(d, exist_ok=True)
print("Results ->", BASE)

import matplotlib; matplotlib.use("Agg")
import re, json, math, time, random, copy, gc, platform
from datetime import datetime, timezone
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_auc_score, roc_curve, confusion_matrix


def download(url, out, quick_bytes=None):
    if os.path.exists(out) and os.path.getsize(out) > 0 and not (quick_bytes and os.path.getsize(out) < quick_bytes * 0.9):
        print("already have", out, os.path.getsize(out) // 2**20, "MB"); return
    if quick_bytes:
        sh(f'curl -L -s -r 0-{quick_bytes} -o "{out}" "{url}"')
    else:
        if sh("which aria2c") == 0:
            sh(f'aria2c -q -x 4 -s 4 -c --auto-file-renaming=false -d "{os.path.dirname(out)}" -o "{os.path.basename(out)}" "{url}"')
        if not os.path.exists(out) or os.path.getsize(out) < 0.95 * EXPECTED_BYTES[os.path.basename(out)]:
            sh(f'wget -q -c -O "{out}" "{url}"')
        assert os.path.getsize(out) >= 0.95 * EXPECTED_BYTES[os.path.basename(out)], "download incomplete - run this cell again"
    print(out, os.path.getsize(out) // 2**20, "MB")

FEAT_FILE = f"{BASE}/features.pkl"
PHISH_FILE, BENIGN_FILE = f"{DATA_DIR}/phishing.json", f"{DATA_DIR}/benign.json"
if not os.path.exists(FEAT_FILE):
    qb = 200_000_000 if QUICK_TEST else None
    download(PHISH_URL, PHISH_FILE, qb)
    download(BENIGN_URL, BENIGN_FILE, qb)
else:
    print("features already extracted:", FEAT_FILE)


_OBJID = re.compile(r'ObjectId\("([0-9a-fA-F]+)"\)')
_NUM   = re.compile(r'Number(?:Int|Long|Double|Decimal)\(\s*"?(-?[0-9.eE+]+)"?\s*\)')
_ISOD  = re.compile(r'ISODate\("([^"]+)"\)')
_OTHER = re.compile(r'\b(?:Timestamp|BinData|UUID|NumberLong)\([^)]*\)')

def to_json(txt):
    if "(" in txt:
        txt = _OBJID.sub(r'"\1"', txt)
        txt = _NUM.sub(r"\1", txt)
        txt = _ISOD.sub(r'{"$date":"\1"}', txt)
        txt = _OTHER.sub("null", txt)
    return json.loads(txt)

def iter_records(path, keep_prob=1.0, seed=0, stats_out=None):
    """Yields parsed records. A record starts at a line '{' and ends at a line '}' or '},' (column 0)."""
    rng = random.Random(seed)
    buf, state, n_ok, n_err, n_seen = [], None, 0, 0, 0   # state: None=outside, True=keeping, False=skipping
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if state is None:
                if s == "{" or s == ",{":
                    n_seen += 1
                    state = rng.random() < keep_prob
                    buf = ["{"] if state else []
                continue
            if s == "}" or s == "},":
                if state:
                    buf.append("}")
                    try:
                        yield to_json("\n".join(buf)); n_ok += 1
                    except Exception:
                        n_err += 1
                state, buf = None, []
                continue
            if state:
                buf.append(s)
    if stats_out is not None:
        stats_out.update(dict(seen=n_seen, ok=n_ok, err=n_err))


try:
    import tldextract
    _tld = tldextract.TLDExtract(include_psl_private_domains=False)
    def reg_domain(d):
        e = _tld(d); return (e.domain + "." + e.suffix) if e.suffix else e.domain
    def subdomain_part(d): return _tld(d).subdomain
except ImportError:   # local fallback (tests only)
    def reg_domain(d): p = d.split("."); return ".".join(p[-2:])
    def subdomain_part(d): return ".".join(d.split(".")[:-2])

def parse_date(v):
    if v is None: return None
    if isinstance(v, dict):
        v = v.get("$date")
        if isinstance(v, dict): v = v.get("$numberLong")
        if v is None: return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v / 1000, tz=timezone.utc)
    s = str(v).strip().replace("Z", "+00:00")
    s = re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", s)
    try:
        dt = datetime.fromisoformat(s)
    except Exception:
        try: dt = pd.Timestamp(s).to_pydatetime()
        except Exception: return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

def days(a, b):
    return (a - b).total_seconds() / 86400.0 if (a is not None and b is not None) else np.nan

def entropy(s):
    if not s: return 0.0
    p = np.array(list(pd.Series(list(s)).value_counts())) / len(s)
    return float(-(p * np.log2(p)).sum())

SUSP_TLD = {"xyz","top","club","online","site","website","info","live","shop","icu","buzz","cyou","rest","work","click","link","app","dev","page","ru","tk","ml","ga","cf","gq","cn"}
FREE_CA  = re.compile(r"^(R\d+|E\d+)$|let'?s ?encrypt|zerossl|cpanel|sectigo.*dv|gts|^w[re]\d|cloudflare|google trust", re.I)
PRIVACY  = re.compile(r"privacy|redacted|proxy|whoisguard|withheld|contact privacy|domains by proxy|not disclosed", re.I)

def lexical(d):
    sub = subdomain_part(d)
    return {
        "lex_len": len(d), "lex_dots": d.count("."), "lex_hyph": d.count("-"),
        "lex_digit_ratio": sum(c.isdigit() for c in d) / max(len(d), 1),
        "lex_entropy": entropy(d), "lex_sub_labels": (sub.count(".") + 1) if sub else 0,
        "lex_ip_like": int(bool(re.search(r"\d{1,3}[-.]\d{1,3}[-.]\d{1,3}[-.]\d{1,3}", d))),
        "lex_punycode": int("xn--" in d), "lex_susp_tld": int(d.rsplit(".", 1)[-1] in SUSP_TLD),
        "lex_max_label": max((len(x) for x in d.split(".")), default=0),
        "lex_vowel_ratio": sum(c in "aeiou" for c in d) / max(sum(c.isalpha() for c in d), 1),
    }

def features(r, label):
    d = (r.get("domain_name") or "").strip().lower().rstrip(".")
    ev, src_on = parse_date(r.get("evaluated_on")), parse_date(r.get("sourced_on"))
    out = {"domain": d, "label": label, "reg_domain": reg_domain(d) if d else "",
           "sourced_on": src_on.isoformat() if src_on else None, "url": r.get("url") or ""}
    out.update(lexical(d))

    # ---- DNS / IP group ----
    dns = r.get("dns") or {}
    ttls = dns.get("ttls") or {}; dnssec = dns.get("dnssec") or {}; rem = dns.get("remarks") or {}
    soa = dns.get("zone_SOA") or dns.get("SOA") or {}
    txt = dns.get("TXT") or []
    ips = r.get("ip_data") or []
    rtts = [((ip.get("remarks") or {}).get("average_rtt") or 0.0) for ip in ips]
    alive = [bool((ip.get("remarks") or {}).get("is_alive")) for ip in ips]
    asns = {(ip.get("asn") or {}).get("asn") for ip in ips if ip.get("asn")}
    ctry = {(ip.get("geo") or {}).get("country_code") for ip in ips if ip.get("geo")}
    ip_reg = [parse_date((ip.get("rdap") or {}).get("registration_date")) for ip in ips if ip.get("rdap")]
    zone = rem.get("zone") or ""
    out.update({
        "m_dns": int(bool(dns)),
        "dns_nA": len(dns.get("A") or []), "dns_nAAAA": len(dns.get("AAAA") or []),
        "dns_cname": int(bool(dns.get("CNAME"))), "dns_nMX": len(dns.get("MX") or []),
        "dns_nNS": len(dns.get("NS") or []), "dns_nTXT": len(txt),
        "dns_spf": int(any("v=spf1" in str(t).lower() for t in txt)),
        "dns_ttlA": ttls.get("A", np.nan), "dns_ttl_max": max([v for v in ttls.values() if isinstance(v, (int, float))], default=np.nan),
        "dns_sec_A": dnssec.get("A", np.nan), "dns_has_dnskey": int(bool(rem.get("has_dnskey"))),
        "dns_zone_selfsign": int(bool(rem.get("zone_dnskey_selfsign_ok"))),
        "dns_soa_minttl": soa.get("min_ttl", np.nan), "dns_soa_refresh": soa.get("refresh", np.nan),
        "dns_soa_expire": soa.get("expire", np.nan),
        "dns_no_ips": int(bool((r.get("remarks") or {}).get("dns_had_no_ips"))),
        "dns_depth_below_zone": (d.count(".") - zone.count(".")) if zone and d.endswith(zone) else np.nan,
        "ip_n": len(ips), "ip_n_asn": len(asns), "ip_n_country": len(ctry),
        "ip_rtt_mean": float(np.mean([x for x in rtts if x > 0])) if any(x > 0 for x in rtts) else np.nan,
        "ip_frac_alive": float(np.mean(alive)) if alive else np.nan,
        "ip_net_age_min": min([days(ev, x) for x in ip_reg if x], default=np.nan),
    })

    # ---- RDAP / WHOIS group ----
    rd = r.get("rdap")
    if isinstance(rd, dict) and rd:
        reg, exp, chg = parse_date(rd.get("registration_date")), parse_date(rd.get("expiration_date")), parse_date(rd.get("last_changed_date"))
        ents = rd.get("entities") or {}
        names = " ".join(str(e.get("name", "")) for lst in ents.values() if isinstance(lst, list) for e in lst if isinstance(e, dict))
        registrar = " ".join(str(e.get("name", "")) for e in (ents.get("registrar") or []) if isinstance(e, dict)).strip()
        out.update({
            "m_rdap": 1,
            "rdap_age": days(ev, reg), "rdap_age_at_report": days(src_on, reg),
            "rdap_to_expiry": days(exp, ev), "rdap_span": days(exp, reg), "rdap_since_change": days(ev, chg),
            "rdap_n_status": len(rd.get("status") or []), "rdap_n_ns": len(rd.get("nameservers") or []),
            "rdap_has_registrar": int(bool(registrar)), "rdap_privacy": int(bool(PRIVACY.search(names))),
            "rdap_dnssec": int(bool(rd.get("dnssec"))), "rdap_is_subdomain_owner": int((rd.get("name") or "").lower() != d),
        })
    else:
        out.update({"m_rdap": 0})

    # ---- TLS group ----
    t = r.get("tls")
    certs = (t or {}).get("certificates") or [] if isinstance(t, dict) else []
    tls_ev = parse_date((r.get("remarks") or {}).get("tls_evaluated_on")) or ev
    if certs:
        leaf = certs[0]
        vs, ve = parse_date(leaf.get("validity_start")), parse_date(leaf.get("validity_end"))
        issuer = (leaf.get("common_name") or "").replace("'>", "").strip()   # dataset note: this field holds the issuer CN
        san = next((e.get("value", "") for e in (leaf.get("extensions") or []) if e.get("name") == "subjectAltName"), "")
        sans = [x.strip()[4:].lower() for x in san.split(",") if x.strip().lower().startswith("dns:")]
        match = any(d == s or (s.startswith("*.") and d.endswith(s[1:])) for s in sans)
        out.update({
            "m_tls": 1, "tls_v13": int((t.get("protocol") or "") == "TLSv1.3"), "tls_n_certs": len(certs),
            "tls_valid_days": (leaf.get("valid_len") or np.nan) / 86400.0 if leaf.get("valid_len") else days(ve, vs),
            "tls_cert_age": days(tls_ev, vs), "tls_free_ca": int(bool(FREE_CA.search(issuer))),
            "tls_has_org": int(bool(leaf.get("organization"))), "tls_n_san": len(sans),
            "tls_wildcard": int(any(s.startswith("*.") for s in sans)), "tls_san_match": int(match),
            "tls_n_ext": leaf.get("extension_count", len(leaf.get("extensions") or [])),
        })
    else:
        out.update({"m_tls": 0})
    return out

GROUPS = {
    "lex":  ["lex_len","lex_dots","lex_hyph","lex_digit_ratio","lex_entropy","lex_sub_labels","lex_ip_like","lex_punycode","lex_susp_tld","lex_max_label","lex_vowel_ratio"],
    "dns":  ["dns_nA","dns_nAAAA","dns_cname","dns_nMX","dns_nNS","dns_nTXT","dns_spf","dns_ttlA","dns_ttl_max","dns_sec_A","dns_has_dnskey","dns_zone_selfsign","dns_soa_minttl","dns_soa_refresh","dns_soa_expire","dns_no_ips","dns_depth_below_zone","ip_n","ip_n_asn","ip_n_country","ip_rtt_mean","ip_frac_alive","ip_net_age_min"],
    "rdap": ["rdap_age","rdap_to_expiry","rdap_span","rdap_since_change","rdap_n_status","rdap_n_ns","rdap_has_registrar","rdap_privacy","rdap_dnssec","rdap_is_subdomain_owner"],
    "tls":  ["tls_v13","tls_n_certs","tls_valid_days","tls_cert_age","tls_free_ca","tls_has_org","tls_n_san","tls_wildcard","tls_san_match","tls_n_ext"],
}
NET_GROUPS = ["dns", "rdap", "tls"]
MASK_COL = {"dns": "m_dns", "rdap": "m_rdap", "tls": "m_tls"}


def build_dataset():
    rows, st = [], {}
    for r in iter_records(PHISH_FILE, 1.0, SPLIT_SEED, st):
        if r.get("domain_name"): rows.append(features(r, 1))
    print("phishing records:", st)
    ph = pd.DataFrame(rows).drop_duplicates("domain")
    n_target = int(len(ph) * BENIGN_RATIO)
    keep = 1.0 if QUICK_TEST else min(1.0, 1.15 * n_target / N_BENIGN_TOTAL)
    rows, st = [], {}
    for r in iter_records(BENIGN_FILE, keep, SPLIT_SEED + 1, st):
        if r.get("domain_name"): rows.append(features(r, 0))
    print("benign records:", st, "keep_prob", round(keep, 3))
    be = pd.DataFrame(rows).drop_duplicates("domain")
    be = be[~be["domain"].isin(set(ph["domain"]))]
    if len(be) > n_target: be = be.sample(n_target, random_state=SPLIT_SEED)
    df = pd.concat([ph, be], ignore_index=True)
    for m in MASK_COL.values(): df[m] = df[m].fillna(0).astype(int)
    for g in NET_GROUPS:
        for c in GROUPS[g]:
            if c not in df: df[c] = np.nan
    return df

if os.path.exists(FEAT_FILE):
    df = pd.read_pickle(FEAT_FILE)
else:
    t0 = time.time(); df = build_dataset()
    df.to_pickle(FEAT_FILE)
    print(f"built in {time.time()-t0:.0f}s")
    if DELETE_RAW_AFTER_PARSE and not QUICK_TEST and True:
        for p in [PHISH_FILE, BENIGN_FILE]:
            if os.path.exists(p): os.remove(p)
print(df.shape); print(df["label"].value_counts())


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

df = make_split(df)
stats_tbl = df.groupby(["split", "label"]).agg(n=("domain", "size"), dns=("m_dns", "mean"), rdap=("m_rdap", "mean"), tls=("m_tls", "mean")).round(3)
print(stats_tbl)
stats_tbl.to_csv(f"{BASE}/dataset_stats.csv")
# sanity check: no registered domain in two splits
assert df.groupby("reg_domain")["split"].nunique().max() == 1


def signed_log(x): return np.sign(x) * np.log1p(np.abs(x))

class Prep:
    def fit(self, tr):
        self.cols = {g: GROUPS[g] for g in GROUPS}
        self.mu, self.sd = {}, {}
        for g, cols in self.cols.items():
            X = signed_log(tr[cols].astype(float).values)
            self.mu[g] = np.nanmean(X, 0); self.sd[g] = np.nanstd(X, 0) + 1e-6
            self.mu[g] = np.nan_to_num(self.mu[g]); self.sd[g] = np.nan_to_num(self.sd[g], nan=1.0)
        return self
    def group(self, d, g):
        X = (signed_log(d[self.cols[g]].astype(float).values) - self.mu[g]) / self.sd[g]
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if g in MASK_COL: X = X * d[MASK_COL[g]].values[:, None]
        return X.astype(np.float32)
    def masks(self, d): return d[[MASK_COL[g] for g in NET_GROUPS]].values.astype(np.float32)

tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
prep = Prep().fit(tr)
print({s: len(x) for s, x in zip(["train", "val", "test"], [tr, va, te])})


def pick_threshold(y, p):
    ths = np.unique(np.quantile(p, np.linspace(0, 1, 801)))
    best, best_ok = (0.5, -1), (None, -1)
    neg = max((y == 0).sum(), 1)
    for t in ths:
        pr = (p >= t).astype(int); f = f1_score(y, pr, zero_division=0)
        fpr = ((pr == 1) & (y == 0)).sum() / neg
        if f > best[1]: best = (t, f)
        if fpr <= FPR_TARGET and f > best_ok[1]: best_ok = (t, f)
    return (best_ok[0], True) if best_ok[0] is not None and best_ok[1] > 0 else (best[0], False)

def metrics(y, p, t):
    pr = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, pr), prec=precision_score(y, pr, zero_division=0), rec=recall_score(y, pr, zero_division=0),
                f1=f1_score(y, pr, zero_division=0), auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                fpr=fp / max(fp + tn, 1), thr=float(t))

RUNS_CSV = f"{BASE}/runs.csv"
import glob
def run_path(model, seed): return f"{BASE}/runs/{model}__{seed}.json"
def done(model, seed): return os.path.exists(run_path(model, seed)) and os.path.exists(f"{BASE}/preds/{model}__{seed}.npz")
def load_runs():
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{BASE}/runs/*.json"))]
    out = pd.DataFrame(rows); out.to_csv(RUNS_CSV, index=False); return out

def record(model, seed, yv, pv, yt, pt, extra):
    t, ok = pick_threshold(yv, pv)
    row = dict(model=model, seed=int(seed), fpr_constrained=bool(ok), **{k: float(v) for k, v in metrics(yt, pt, t).items()}, **extra)
    np.savez_compressed(f"{BASE}/preds/{model}__{seed}.npz", pv=pv, pt=pt, thr=t)
    json.dump(row, open(run_path(model, seed), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"[{model} s{seed}] F1={row['f1']:.4f} FPR={row['fpr']:.4f} AUC={row['auc']:.4f}")
    return row

LAT_CSV = f"{BASE}/latency.csv"
MISS_CSV, IO_CSV = f"{BASE}/missing_signal.csv", f"{BASE}/io_latency.csv"
def record_latency(model, **kw):
    pd.DataFrame([dict(model=model, **kw)]).to_csv(LAT_CSV, mode="a", header=not os.path.exists(LAT_CSV), index=False)


import pickle, resource
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

def X_of(d, groups, with_masks=False):
    X = np.hstack([prep.group(d, g) for g in groups])
    return np.hstack([X, prep.masks(d)]) if with_masks else X

def sk_latency(name, clf, Xte):
    t = []
    if hasattr(clf, "n_jobs"): clf.set_params(n_jobs=1)
    for i in range(min(300, len(Xte))):
        s = time.perf_counter(); clf.predict_proba(Xte[i:i+1]); t.append((time.perf_counter() - s) * 1e3)
    s = time.perf_counter(); clf.predict_proba(Xte); thr = len(Xte) / (time.perf_counter() - s)
    record_latency(name, device="cpu", p50_ms=np.percentile(t, 50), p95_ms=np.percentile(t, 95), p99_ms=np.percentile(t, 99),
                   throughput_per_s=thr, size_mb=len(pickle.dumps(clf)) / 2**20, peak_mem_mb=np.nan)

CLASSIC = {
    "RF_lexical":          (["lex"], False, lambda s: RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=s)),
    "RF_lexical+network":  (["lex"] + NET_GROUPS, True, lambda s: RandomForestClassifier(300, n_jobs=-1, class_weight="balanced", random_state=s)),
}
if XGBClassifier is not None:
    spw = (tr.label == 0).sum() / max((tr.label == 1).sum(), 1)
    CLASSIC["XGB_network_only"] = (NET_GROUPS, True, lambda s: XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.9,
                                                                              colsample_bytree=0.9, scale_pos_weight=spw, random_state=s, n_jobs=-1, eval_metric="logloss"))
for name, (groups, wm, mk) in CLASSIC.items():
    Xtr, Xva, Xte = X_of(tr, groups, wm), X_of(va, groups, wm), X_of(te, groups, wm)
    for s in SEEDS:
        if done(name, s): continue
        t0 = time.time(); clf = mk(s).fit(Xtr, tr.label.values); tt = time.time() - t0
        record(name, s, va.label.values, clf.predict_proba(Xva)[:, 1], te.label.values, clf.predict_proba(Xte)[:, 1],
               dict(train_s=tt, epochs_to_best=np.nan))
        if s == SEEDS[0]: sk_latency(name, clf, Xte)


import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging; hf_logging.set_verbosity_error()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
DISTIL, ROBERTA = "distilbert-base-uncased", "roberta-base"

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
_tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=50000, sublinear_tf=True).fit(tr.domain)
_svd = TruncatedSVD(128, random_state=SPLIT_SEED).fit(_tfidf.transform(tr.domain))
def tfidf_vec(d):
    Z = _svd.transform(_tfidf.transform(d.domain)); return ((Z - _svd_mu) / _svd_sd).astype(np.float32)
_Ztr = _svd.transform(_tfidf.transform(tr.domain)); _svd_mu, _svd_sd = _Ztr.mean(0), _Ztr.std(0) + 1e-6

_tok_cache = {}
def tokens(name, d, key):
    k = (name, key)
    if k not in _tok_cache:
        tok = AutoTokenizer.from_pretrained(name)
        enc = tok(list(d.domain), truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="np")
        _tok_cache[k] = (enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64))
    return _tok_cache[k]

class DS(Dataset):
    def __init__(self, d, enc_name, key, groups):
        self.ids, self.att = tokens(enc_name, d, key)
        self.lex = prep.group(d, "lex")
        self.net = {g: prep.group(d, g) for g in groups}
        self.mask = prep.masks(d)
        self.tf = tfidf_vec(d)
        self.y = d.label.values.astype(np.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        b = dict(ids=self.ids[i], att=self.att[i], lex=self.lex[i], mask=self.mask[i], tf=self.tf[i], y=self.y[i])
        for g, X in self.net.items(): b["net_" + g] = X[i]
        return b

class TextOnly(nn.Module):
    def __init__(self, enc):
        super().__init__(); self.enc = AutoModel.from_pretrained(enc); H = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(H, 1))
    def forward(self, b, train=False):
        return self.head(self.enc(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state[:, 0]).squeeze(-1)

class PhishGuardXAI(nn.Module):   # approximate re-implementation of [11]
    def __init__(self, enc, n_lex):
        super().__init__(); self.enc = AutoModel.from_pretrained(enc); H = self.enc.config.hidden_size
        self.fw = nn.Parameter(torch.randn(n_lex, H) * 0.02); self.fb = nn.Parameter(torch.zeros(n_lex, H))
        self.t2f = nn.MultiheadAttention(H, 8, batch_first=True); self.f2t = nn.MultiheadAttention(H, 8, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * H, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
    def forward(self, b, train=False):
        T = self.enc(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state
        Fe = b["lex"].unsqueeze(-1) * self.fw + self.fb
        a, _ = self.t2f(T, Fe, Fe); c, _ = self.f2t(Fe, T, T, key_padding_mask=(b["att"] == 0))
        m = b["att"].unsqueeze(-1).float(); tpool = (a * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(torch.cat([tpool, c.mean(1)], -1)).squeeze(-1)

class EdgePhish(nn.Module):   # approximate re-implementation of [13]
    def __init__(self, enc, n_tf=128, d=256):
        super().__init__(); self.enc = AutoModel.from_pretrained(enc); H = self.enc.config.hidden_size
        self.ps, self.pt = nn.Linear(H, d), nn.Linear(n_tf, d); self.g = nn.Linear(H + n_tf, 1)
        self.head = nn.Sequential(nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))
    def forward(self, b, train=False):
        h = self.enc(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state[:, 0]
        a = torch.sigmoid(self.g(torch.cat([h, b["tf"]], -1)))
        return self.head(a * self.ps(h) + (1 - a) * self.pt(b["tf"])).squeeze(-1)

class NetBERT(nn.Module):     # ours
    def __init__(self, enc, n_lex, group_dims, mod_drop=MOD_DROP_P, d=256, e=64):
        super().__init__(); self.enc = AutoModel.from_pretrained(enc); H = self.enc.config.hidden_size
        self.groups, self.mod_drop = list(group_dims), mod_drop
        self.pu = nn.Sequential(nn.Linear(H + n_lex, d), nn.GELU(), nn.Dropout(0.1))
        self.ge = nn.ModuleDict({g: nn.Sequential(nn.Linear(k, e), nn.GELU(), nn.Linear(e, e)) for g, k in group_dims.items()})
        G = len(self.groups)
        if G:
            self.gate = nn.Linear(d + e * G + G, d)
            self.Wn = nn.Linear(e * G, d, bias=False)   # no bias: all signals missing => z == h_u exactly
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
        self.idx = [NET_GROUPS.index(g) for g in self.groups]
    def forward(self, b, train=False, drop_mask=None):
        h = self.enc(input_ids=b["ids"], attention_mask=b["att"]).last_hidden_state[:, 0]
        hu = self.pu(torch.cat([h, b["lex"]], -1))
        if not self.groups: return self.head(hu).squeeze(-1)
        m = b["mask"][:, self.idx]
        if train and self.mod_drop > 0:
            m = m * (torch.rand_like(m) >= self.mod_drop).float()
        if drop_mask is not None: m = m * drop_mask[:, self.idx]
        E = torch.cat([self.ge[g](b["net_" + g]) * m[:, i:i+1] for i, g in enumerate(self.groups)], -1)
        alpha = torch.sigmoid(self.gate(torch.cat([hu, E, m], -1)))
        return self.head(hu + alpha * self.Wn(E)).squeeze(-1)

def to_dev(b): return {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

@torch.no_grad()
def predict(model, dl, drop_fn=None):
    model.eval(); out = []
    for b in dl:
        b = to_dev(b)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            kw = {"drop_mask": drop_fn(b["mask"])} if drop_fn else {}
            out.append(torch.sigmoid(model(b, **kw).float()).cpu().numpy())
    return np.concatenate(out)

def train_model(model, dl_tr, dl_va, yv, seed):
    model.to(DEV)
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": LR_ENC}, {"params": head_p, "lr": LR_HEAD}], weight_decay=0.01)
    steps = EPOCHS * len(dl_tr); sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    pos_w = torch.tensor((tr.label == 0).sum() / max((tr.label == 1).sum(), 1), device=DEV, dtype=torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    best, best_state, best_ep, hist, t0 = -1, None, 0, [], time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for b in dl_tr:
            b = to_dev(b); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                logit = model(b, train=True)
            loss = F.binary_cross_entropy_with_logits(logit.float(), b["y"], pos_weight=pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        pv = predict(model, dl_va); f = f1_score(yv, (pv >= 0.5).astype(int), zero_division=0); hist.append(f)
        print(f"  epoch {ep}: val F1@0.5 = {f:.4f}  ({time.time()-t0:.0f}s)")
        if f > best: best, best_ep, best_state = f, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return dict(train_s=time.time() - t0, epochs_to_best=best_ep, val_f1_curve=";".join(f"{x:.4f}" for x in hist))

@torch.no_grad()
def tf_latency(name, model, ds):
    model.eval(); n = min(300, len(ds)); res = {}
    for dev in (["cuda"] if DEV == "cuda" else []) + ["cpu"]:
        m = model.to(dev); t = []
        if dev == "cuda": torch.cuda.reset_peak_memory_stats()
        k = n if dev == "cuda" else min(100, n)
        for i in range(k + 10):
            b = {kk: (torch.as_tensor(v).unsqueeze(0).to(dev) if not isinstance(v, (float, np.floating)) else torch.tensor([v]).to(dev)) for kk, v in ds[i].items()}
            if dev == "cuda": torch.cuda.synchronize()
            s = time.perf_counter(); m(b)
            if dev == "cuda": torch.cuda.synchronize()
            if i >= 10: t.append((time.perf_counter() - s) * 1e3)
        thr = np.nan
        if dev == "cuda":
            dl = DataLoader(ds, batch_size=256); bs = [to_dev(b) for _, b in zip(range(8), dl)]
            torch.cuda.synchronize(); s = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                for b in bs: m(b)
            torch.cuda.synchronize(); thr = sum(len(b["y"]) for b in bs) / (time.perf_counter() - s)
        record_latency(name, device=dev, p50_ms=np.percentile(t, 50), p95_ms=np.percentile(t, 95), p99_ms=np.percentile(t, 99),
                       throughput_per_s=thr, size_mb=sum(p.numel() * p.element_size() for p in m.parameters()) / 2**20,
                       peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else np.nan)
    model.to(DEV)

def run_tf(name, make, enc, seeds, groups=NET_GROUPS, keep_model=False):
    ds = {s: DS(d, enc, (s, enc), groups) for s, d in [("train", tr), ("val", va), ("test", te)]}
    kept = {}
    for seed in seeds:
        if done(name, seed): continue
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        g = torch.Generator(); g.manual_seed(seed)
        dl_tr = DataLoader(ds["train"], batch_size=BATCH, shuffle=True, generator=g, num_workers=2, pin_memory=True, drop_last=True)
        dl_va = DataLoader(ds["val"], batch_size=512, num_workers=2); dl_te = DataLoader(ds["test"], batch_size=512, num_workers=2)
        print(f"== {name} seed {seed}")
        model = make(); info = train_model(model, dl_tr, dl_va, va.label.values, seed)
        pv, pt = predict(model, dl_va), predict(model, dl_te)
        record(name, seed, va.label.values, pv, te.label.values, pt, info)
        if seed == seeds[0]: tf_latency(name, model, ds["test"])
        if keep_model: kept[seed] = (model.cpu(), dl_te)
        else: del model
        gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
    return kept

n_lex = len(GROUPS["lex"]); gdim = {g: len(GROUPS[g]) for g in NET_GROUPS}

run_tf("DistilBERT_text", lambda: TextOnly(DISTIL), DISTIL, SEEDS)
if RUN_ROBERTA:
    run_tf("RoBERTa_text", lambda: TextOnly(ROBERTA), ROBERTA, SEEDS)
run_tf("PhishGuardXAI_reimpl", lambda: PhishGuardXAI(DISTIL, n_lex), DISTIL, SEEDS)
run_tf("EdgePhish5G_reimpl", lambda: EdgePhish(DISTIL), DISTIL, SEEDS)


MISS_CSV = f"{BASE}/missing_signal.csv"
DROP_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

def missing_test(name, kept):
    for seed, (model, dl_te) in kept.items():
        model.to(DEV); yt = te.label.values
        thr = float(np.load(f"{BASE}/preds/{name}__{seed}.npz")["thr"])
        rows = []
        for p in DROP_LEVELS:
            gen = torch.Generator(device=DEV); gen.manual_seed(1000 + seed)
            fn = lambda m, p=p: (torch.rand(m.shape, device=m.device, generator=gen) >= p).float()
            pt = predict(model, dl_te, drop_fn=fn); mt = metrics(yt, pt, thr)
            rows.append(dict(model=name, seed=seed, drop=p, which="all_random", **mt))
        for gi, g in enumerate(NET_GROUPS):
            fn = lambda m, gi=gi: torch.ones_like(m).index_fill_(1, torch.tensor([gi], device=m.device), 0.0)
            pt = predict(model, dl_te, drop_fn=fn); rows.append(dict(model=name, seed=seed, drop=1.0, which="only_" + g + "_removed", **metrics(yt, pt, thr)))
        pd.DataFrame(rows).to_csv(MISS_CSV, mode="a", header=not os.path.exists(MISS_CSV), index=False)
        model.cpu(); torch.cuda.empty_cache() if DEV == "cuda" else None

kept = run_tf("NetBERT", lambda: NetBERT(DISTIL, n_lex, gdim), DISTIL, SEEDS, keep_model=True)
missing_test("NetBERT", kept)
kept = run_tf("NetBERT_noModDrop", lambda: NetBERT(DISTIL, n_lex, gdim, mod_drop=0.0), DISTIL, SEEDS, keep_model=True)
missing_test("NetBERT_noModDrop", kept); del kept; gc.collect()


for name, groups in [("Abl_URL+lex_only", []), ("Abl_+DNS", ["dns"]), ("Abl_+RDAP", ["rdap"]), ("Abl_+TLS", ["tls"])]:
    run_tf(name, lambda groups=groups: NetBERT(DISTIL, n_lex, {g: gdim[g] for g in groups}), DISTIL, ABL_SEEDS, groups=groups)


IO_CSV = f"{BASE}/io_latency.csv"
if RUN_LIVE_IO and not os.path.exists(IO_CSV):
    import socket, ssl, concurrent.futures as cf, io, zipfile, urllib.request
    import dns.resolver, whois
    _EX = cf.ThreadPoolExecutor(64)   # never waits for a hung lookup; it just stops timing it
    def timed(fn, timeout):
        s = time.perf_counter(); fut = _EX.submit(fn)
        try: fut.result(timeout=timeout); ok = 1
        except Exception: ok = 0
        return (time.perf_counter() - s) * 1e3, ok
    def q_dns(d):
        r = dns.resolver.Resolver(); r.cache = None; r.lifetime = 2.0; r.resolve(d, "A")
    def q_tls(d):
        ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
        with socket.create_connection((d, 443), timeout=3) as s:
            with ctx.wrap_socket(s, server_hostname=d) as ss: ss.getpeercert(binary_form=True)
    def q_whois(d): whois.whois(reg_domain(d))
    try:
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen("https://tranco-list.eu/top-1m.csv.zip", timeout=30).read()))
        top = pd.read_csv(z.open(z.namelist()[0]), header=None)[1].tolist()
        benign = random.Random(0).sample(top[:100000], LIVE_IO_N)
    except Exception as e:
        print("Tranco unavailable, using test benign domains:", e); benign = te[te.label == 0].domain.sample(LIVE_IO_N, random_state=0).tolist()
    try:
        feed = urllib.request.urlopen("https://openphish.com/feed.txt", timeout=30).read().decode().split()
        from urllib.parse import urlparse
        phish = list(dict.fromkeys(urlparse(u).hostname for u in feed if urlparse(u).hostname))[:LIVE_IO_N]
    except Exception as e:
        print("OpenPhish feed unavailable:", e); phish = []
    rows = []
    for cls, doms in [("benign", benign), ("phishing", phish)]:
        for d in doms:
            dn, okd = timed(lambda: q_dns(d), 2.5); dc, _ = timed(lambda: q_dns(d), 2.5)
            tl, okt = timed(lambda: q_tls(d), 4); wh, okw = timed(lambda: q_whois(d), 6)
            rows.append(dict(cls=cls, domain=d, dns_ms=dn, dns_ok=okd, dns_repeat_ms=dc, tls_ms=tl, tls_ok=okt, whois_ms=wh, whois_ok=okw))
    pd.DataFrame(rows).to_csv(IO_CSV, index=False)
if os.path.exists(IO_CSV):
    io_df = pd.read_csv(IO_CSV)
    print(io_df.groupby("cls")[["dns_ms", "dns_repeat_ms", "tls_ms", "whois_ms", "dns_ok", "tls_ok", "whois_ok"]].median().round(1))


import matplotlib; import matplotlib.pyplot as plt
runs = load_runs().drop_duplicates(["model", "seed"], keep="last")
lat = pd.read_csv(LAT_CSV).drop_duplicates(["model", "device"], keep="last") if os.path.exists(LAT_CSV) else pd.DataFrame()

def ci95(x):
    x = np.asarray(x, float); n = len(x)
    return (stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan

def fmt(x): return f"{100*np.mean(x):.2f} ± {100*np.std(x, ddof=1) if len(x) > 1 else 0:.2f}"
MAIN = ["RF_lexical", "XGB_network_only", "RF_lexical+network", "DistilBERT_text", "RoBERTa_text", "PhishGuardXAI_reimpl", "EdgePhish5G_reimpl", "NetBERT"]
rows = []
for m in [x for x in MAIN if x in set(runs.model)]:
    r = runs[runs.model == m]; L = lat[lat.model == m] if len(lat) else lat
    cpu = L[L.device == "cpu"]; gpu = L[L.device == "cuda"]
    rows.append({"Model": m, "n_seeds": len(r), "F1 (%)": fmt(r.f1), "F1 95% CI (±pp)": round(100 * ci95(r.f1), 2),
                 "Accuracy (%)": fmt(r.acc), "Precision (%)": fmt(r.prec), "Recall (%)": fmt(r.rec), "AUC": f"{r.auc.mean():.4f}",
                 "FPR (%)": fmt(r.fpr), "FPR<=0.5% thr. found": f"{int(r.fpr_constrained.sum())}/{len(r)}",
                 "CPU p50 / p95 (ms)": f"{cpu.p50_ms.iloc[0]:.2f} / {cpu.p95_ms.iloc[0]:.2f}" if len(cpu) else "",
                 "GPU p50 (ms)": f"{gpu.p50_ms.iloc[0]:.2f}" if len(gpu) else "",
                 "Throughput (URLs/s)": f"{(gpu if len(gpu) else cpu).throughput_per_s.iloc[0]:.0f}" if len(cpu) else "",
                 "Model size (MB)": f"{cpu.size_mb.iloc[0]:.1f}" if len(cpu) else "",
                 "Peak GPU mem (MB)": f"{gpu.peak_mem_mb.iloc[0]:.0f}" if len(gpu) else "",
                 "Epochs to best": f"{r.epochs_to_best.mean():.1f}" if r.epochs_to_best.notna().any() else "",
                 "Train time (s)": f"{r.train_s.mean():.0f}"})
table2 = pd.DataFrame(rows); table2.to_csv(f"{BASE}/table2_comparison.csv", index=False)
print(table2.to_string())

# McNemar: NetBERT vs every other model, per seed
mc = []
for m in [x for x in MAIN if x in set(runs.model) and x != "NetBERT"]:
    for s in sorted(set(runs[runs.model == m].seed) & set(runs[runs.model == "NetBERT"].seed)):
        a, b = np.load(f"{BASE}/preds/NetBERT__{s}.npz"), np.load(f"{BASE}/preds/{m}__{s}.npz")
        y = te.label.values; ca = (a["pt"] >= a["thr"]) == y; cb = (b["pt"] >= b["thr"]) == y
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        mc.append(dict(baseline=m, seed=s, netbert_right_baseline_wrong=n01, baseline_right_netbert_wrong=n10, p_value=p))
if mc:
    mc = pd.DataFrame(mc); mc.to_csv(f"{BASE}/mcnemar.csv", index=False)
    print(mc.groupby("baseline").agg(max_p=("p_value", "max"), seeds_p_lt_005=("p_value", lambda x: int((x < 0.05).sum()))))

# Table III: ablation
ABL = ["Abl_URL+lex_only", "Abl_+DNS", "Abl_+RDAP", "Abl_+TLS", "NetBERT", "NetBERT_noModDrop"]
base_f1 = runs[runs.model == "Abl_URL+lex_only"].f1.mean() if "Abl_URL+lex_only" in set(runs.model) else np.nan
sub_rows = []
for m in [x for x in ABL if x in set(runs.model)]:
    r = runs[runs.model == m]
    sub_rows.append({"Configuration": m, "n_seeds": len(r), "F1 (%)": fmt(r.f1), "ΔF1 vs URL+lex (pp)": round(100 * (r.f1.mean() - base_f1), 2), "FPR (%)": fmt(r.fpr)})
table3 = pd.DataFrame(sub_rows)

# early-stage / alive-domain subsets (seed-averaged)
young7, young30 = (te.rdap_age_at_report < 7).values, (te.rdap_age_at_report < 30).values
alive = ((te.dns_nA.fillna(0) > 0) | (te.ip_n.fillna(0) > 0)).values
def subset_f1(m, mask):
    vals = []
    for s in runs[runs.model == m].seed:
        z = np.load(f"{BASE}/preds/{m}__{s}.npz"); y = te.label.values[mask]
        if len(y) and len(set(y)) > 1: vals.append(f1_score(y, (z["pt"][mask] >= z["thr"]).astype(int)))
        elif len(y): vals.append(recall_score(y, (z["pt"][mask] >= z["thr"]).astype(int), zero_division=0))
    return f"{100*np.mean(vals):.2f}" if vals else ""
for row in sub_rows:
    row["F1, domain < 7 days (%)"] = subset_f1(row["Configuration"], young7)
    row["F1, domain < 30 days (%)"] = subset_f1(row["Configuration"], young30)
    row["F1, live domains only (%)"] = subset_f1(row["Configuration"], alive)
table3 = pd.DataFrame(sub_rows); table3.to_csv(f"{BASE}/table3_ablation.csv", index=False); print(table3)
pd.DataFrame([dict(test_total=len(te), young7=int(young7.sum()), young7_phish=int((young7 & (te.label == 1).values).sum()),
                   young30=int(young30.sum()), alive=int(alive.sum()), alive_phish=int((alive & (te.label == 1).values).sum()))]).to_csv(f"{BASE}/subset_sizes.csv", index=False)

# Figure: missing-signal robustness
if os.path.exists(MISS_CSV):
    ms = pd.read_csv(MISS_CSV); ms = ms[ms.which == "all_random"]
    plt.figure(figsize=(5.5, 3.6))
    for m, lab in [("NetBERT", "NetBERT (modality dropout)"), ("NetBERT_noModDrop", "NetBERT, no modality dropout")]:
        g = ms[ms.model == m].groupby("drop").f1.agg(["mean", "std"]).reset_index()
        if len(g): plt.errorbar(100 * g["drop"], 100 * g["mean"], yerr=100 * g["std"].fillna(0), marker="o", capsize=3, label=lab)
    if "DistilBERT_text" in set(runs.model):
        plt.axhline(100 * runs[runs.model == "DistilBERT_text"].f1.mean(), ls="--", c="gray", label="Text-only DistilBERT")
    plt.xlabel("Network lookups missing at test time (%)"); plt.ylabel("F1 (%)"); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{BASE}/figures/fig_missing_signal.png", dpi=200); plt.close()

# Figure: latency breakdown (model inference on CPU + live lookups)
if len(lat) and os.path.exists(IO_CSV):
    io_df = pd.read_csv(IO_CSV); med = io_df[io_df.cls == "phishing"] if (io_df.cls == "phishing").any() else io_df
    cpu = lat[lat.device == "cpu"].set_index("model").p50_ms
    labels = [m for m in ["RF_lexical", "DistilBERT_text", "EdgePhish5G_reimpl", "PhishGuardXAI_reimpl", "NetBERT"] if m in cpu.index]
    parts = {"Model inference (CPU p50)": [cpu[m] for m in labels],
             "DNS lookup": [med.dns_ms.median() if m == "NetBERT" else 0 for m in labels],
             "TLS handshake": [med.tls_ms.median() if m == "NetBERT" else 0 for m in labels],
             "WHOIS/RDAP": [med.whois_ms.median() if m == "NetBERT" else 0 for m in labels]}
    plt.figure(figsize=(6.5, 3.6)); bottom = np.zeros(len(labels))
    for k, v in parts.items(): plt.barh(labels, v, left=bottom, label=k); bottom += np.array(v)
    plt.xscale("symlog"); plt.xlabel("Time per URL (ms, uncached, log scale)"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f"{BASE}/figures/fig_latency_breakdown.png", dpi=200); plt.close()

# Figure: ROC curves (seed 0)
plt.figure(figsize=(4.8, 4.2))
for m in [x for x in MAIN if x in set(runs.model)]:
    s0 = sorted(runs[runs.model == m].seed)[0]; z = np.load(f"{BASE}/preds/{m}__{s0}.npz")
    f, t, _ = roc_curve(te.label.values, z["pt"]); plt.plot(f, t, label=m, lw=1.2)
plt.xscale("log"); plt.xlim(1e-4, 1); plt.xlabel("False-positive rate (log)"); plt.ylabel("True-positive rate"); plt.legend(fontsize=6.5); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{BASE}/figures/fig_roc.png", dpi=200); plt.close()

# environment record
env = dict(python=platform.python_version(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "none",
           quick_test=QUICK_TEST, seeds=str(SEEDS), epochs=EPOCHS, batch=BATCH, maxlen=MAXLEN, n_train=len(tr), n_val=len(va), n_test=len(te))
json.dump(env, open(f"{BASE}/environment.json", "w"), indent=1); print(env)
print('done. results in', BASE)

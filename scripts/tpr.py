import numpy as np, pandas as pd, json
from sklearn.metrics import roc_curve
exec(open("analyze.py").read().split("models=[")[0])
def tpr_at(y,p,f=0.005):
    fpr,tpr,_=roc_curve(y,p); return float(np.interp(f,fpr,tpr))
out={}
for m in ["RF_lexical","XGB_network_only","RF_lexical+network","DistilBERT_text","PhishGuardXAI_reimpl","EdgePhish5G_reimpl","NetBERT","NetBERT_noModDrop","Abl_URL+lex_only","Abl_+DNS","Abl_+RDAP","Abl_+TLS"]:
    n=5 if not m.startswith("Abl") else 3
    v=[tpr_at(yt,P(m,s)[1]) for s in range(n)]
    out[m]=(np.mean(v)*100,np.std(v,ddof=1)*100)
for nm,(a,b) in [("Ens_NetBERT+XGB",("NetBERT","XGB_network_only"))]:
    v=[tpr_at(yt,0.5*P(a,s)[1]+0.5*P(b,s)[1]) for s in range(5)]; out[nm]=(np.mean(v)*100,np.std(v,ddof=1)*100)
for k,(a,b) in out.items(): print(f"{k:24s} TPR@0.5%FPR = {a:.2f} ± {b:.2f}")
json.dump(out,open("tpr_at_fpr.json","w"))

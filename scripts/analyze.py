import numpy as np, pandas as pd, json, glob, os
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from scipy.stats import t as tdist
from scipy.stats import chi2, binom
FPR_T=0.005
df=pd.read_pickle("features.pkl")
rng=np.random.RandomState(42); df=df.copy(); df["_r"]=rng.rand(len(df)); df["_t"]=pd.to_datetime(df["sourced_on"],errors="coerce",utc=True)
split=pd.Series("train",index=df.index)
for y in [0,1]:
    idx=df[df.label==y].sort_values(["_t","_r"]).index; n=len(idx); split[idx[int(.7*n):int(.8*n)]]="val"; split[idx[int(.8*n):]]="test"
df["split"]=split; order={"train":0,"val":1,"test":2}
first=df.assign(o=df.split.map(order)).groupby("reg_domain")["o"].min()
df["split"]=df["reg_domain"].map(first).map({v:k for k,v in order.items()})
va,te=(df[df.split==s].reset_index(drop=True) for s in ["val","test"])
yv,yt=va.label.values,te.label.values
alive=((te.dns_nA.fillna(0)>0)|(te.ip_n.fillna(0)>0)).values
young7=(te.rdap_age_at_report<7).values
def P(m,s):
    z=np.load(f"preds/{m}__{s}.npz"); return z["pv"],z["pt"]
# alignment check
r=json.load(open("runs/NetBERT__0.json")); print("align AUC", roc_auc_score(yt,P("NetBERT",0)[1]), r["auc"])
def pick(y,p):
    ths=np.unique(np.quantile(p,np.linspace(0,1,801))); best=(0.5,-1); bok=(None,-1); neg=max((y==0).sum(),1)
    for t in ths:
        pr=(p>=t).astype(int); f=f1_score(y,pr,zero_division=0); fpr=((pr==1)&(y==0)).sum()/neg
        if f>best[1]: best=(t,f)
        if fpr<=FPR_T and f>bok[1]: bok=(t,f)
    return (bok[0],True) if bok[0] is not None and bok[1]>0 else (best[0],False)
def met(y,p,t):
    pr=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    return dict(f1=f1_score(y,pr,zero_division=0),fpr=fp/max(fp+tn,1),rec=tp/max(tp+fn,1),prec=tp/max(tp+fp,1),acc=(tp+tn)/len(y),auc=roc_auc_score(y,p))
def ci(x):
    x=np.array(x); n=len(x); return x.mean(), (tdist.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan), x.std(ddof=1) if n>1 else np.nan
models=["RF_lexical","XGB_network_only","RF_lexical+network","DistilBERT_text","PhishGuardXAI_reimpl","EdgePhish5G_reimpl","NetBERT"]
rows=[]; predstore={}
def add_ens(name,a,b,w=0.5):
    for s in range(5):
        pva,pta=P(a,s); pvb,ptb=P(b,s)
        # rank-free: average probabilities
        pv=w*pva+(1-w)*pvb; pt=w*pta+(1-w)*ptb
        predstore[(name,s)]=(pv,pt)
add_ens("Ens_NetBERT+XGB","NetBERT","XGB_network_only")
add_ens("Ens_RF+XGB","RF_lexical+network","XGB_network_only")
out=[]
for m in models+["Ens_NetBERT+XGB","Ens_RF+XGB"]:
    R=[]
    for s in range(5):
        pv,pt=predstore[(m,s)] if (m,s) in predstore else P(m,s)
        t,ok=pick(yv,pv); mm=met(yt,pt,t)
        pr=(pt>=t).astype(int)
        mm["f1_alive"]=f1_score(yt[alive],pr[alive],zero_division=0); mm["f1_young7"]=f1_score(yt[young7],pr[young7],zero_division=0)
        mm["fpr_alive"]=((pr[alive]==1)&(yt[alive]==0)).sum()/max((yt[alive]==0).sum(),1)
        mm["ok"]=ok; mm["seed"]=s; R.append(mm)
    d=pd.DataFrame(R); row={"Model":m}
    for k in ["f1","fpr","rec","prec","acc","auc","f1_alive","fpr_alive","f1_young7"]:
        mu,h,sd=ci(d[k]); row[k]=mu; row[k+"_ci"]=h; row[k+"_sd"]=sd
    row["thr_ok"]=int(d.ok.sum()); out.append(row)
res=pd.DataFrame(out); res.to_csv("final_metrics.csv",index=False)
pd.set_option("display.width",250); print((res[["Model","f1","f1_sd","f1_ci","fpr","fpr_sd","auc","f1_alive","f1_young7","thr_ok"]]).round(4).to_string())
# McNemar NetBERT vs ensembles / XGB (seed-wise, exact)
def mcn(pa,pb,s,ta,tb):
    a=(pa>=ta)==(yt==1); b=(pb>=tb)==(yt==1)
    n01=int((a&~b).sum()); n10=int((~a&b).sum()); n=n01+n10
    p=min(1.0,2*binom.cdf(min(n01,n10),n,0.5)) if n else 1.0
    return n01,n10,p
mc=[]
for other in ["XGB_network_only","Ens_NetBERT+XGB","Ens_RF+XGB","RF_lexical+network"]:
    for s in range(5):
        pva,pta=P("NetBERT",s); pvb,ptb=predstore[(other,s)] if (other,s) in predstore else P(other,s)
        ta,_=pick(yv,pva); tb,_=pick(yv,pvb); n01,n10,p=mcn(pta,ptb,s,ta,tb); mc.append((other,s,n01,n10,p))
mcd=pd.DataFrame(mc,columns=["vs","seed","netbert_only_right","other_only_right","p"]); mcd.to_csv("mcnemar_extra.csv",index=False); print(mcd.groupby("vs").agg(nb=("netbert_only_right","mean"),ot=("other_only_right","mean"),pmax=("p","max")).round(4))
# FPR above target per model on test
print(res[["Model","fpr","fpr_ci"]].round(5))
# class balance in test
print("test pos rate",yt.mean(), "alive pos rate",yt[alive].mean(), "young7 n",young7.sum(), yt[young7].mean())

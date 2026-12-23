import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
import json
from pathlib import Path
from time import perf_counter
import autograd.numpy as an
from autograd import grad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from paths import ARTIFACTS as W, DATA
SEEDS = (0, 42, 123, 2026, 777)
N = 8
bits = (np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1
signs = 1 - 2 * bits
readout = np.column_stack([signs, signs * np.roll(signs, -1, axis=1)])
perm = [np.arange(256) ^ (128 >> i) for i in range(N)]

def feature_map(x, params=None):
    state = np.tile(np.eye(1, 256, dtype=complex), (len(x), 1))
    k = 0
    for _ in range(2):
        for i in range(N):
            state = (state * signs[:, i] + state[:, perm[i]]) / np.sqrt(2)
            a = x[:, i] if params is None else params[k] * x[:, i]
            k += 1
            state = state * an.exp(-.5j * a[:, None] * signs[:, i])
            if params is None:
                a = x[:, i:i+1] / 2
                state = an.cos(a) * state - an.sin(a) * signs[:, i] * state[:, perm[i]]
        if params is not None:
            for i in range(N):
                a = (params[k] * x[:, i:i+1] + params[k+1]) / 2
                k += 2
                state = an.cos(a) * state - an.sin(a) * signs[:, i] * state[:, perm[i]]
            for i in range(N):
                a = params[k] / 2
                k += 1
                state = an.cos(a) * state - 1j * an.sin(a) * state[:, perm[i]]
        for i in range(N):
            j = (i+1) % N
            a = x[:, i] * x[:, j]
            if params is not None:
                a = params[k]*a + params[k+1]*x[:, i] + params[k+2]*x[:, j] + params[k+3]
                k += 4
            state = state * an.exp(-.5j * a[:, None] * (signs[:, i]*signs[:, j]))
    return an.dot(an.real(state * an.conj(state)), readout)

def center(k):
    return k-k.mean(0)-k.mean(1, keepdims=True)+k.mean()

def alignment(k, target, centered):
    if centered:
        k, target = center(k), center(target)
    return an.sum(k*target) / (an.sqrt(an.sum(k*k)*an.sum(target*target)) + 1e-15)

def calibration(x,y,seed):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    rows = np.concatenate([rng.choice(np.flatnonzero(y==c), 80//len(classes) + (i < 80%len(classes)), replace=False)
                          for i,c in enumerate(classes)])
    return x[rows], (y[rows,None]==y[None,rows]).astype(float), rng.uniform(-.1,.1,128)

def learn(x, target, initial, centered):
    p = initial.copy()
    def score(par):
        e = feature_map(x, par)
        return alignment(an.dot(e,e.T), target, centered)
    derivative = grad(score)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    for t in range(1, 16):
        g = derivative(p)
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        p += .05*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return p

def embeddings(x,p):
    return np.concatenate([feature_map(x[i:i+256],p) for i in range(0,len(x),256)])

def condition(a,b,y,kind,seed):
    s = StandardScaler()
    a,b=s.fit_transform(a),s.transform(b)
    details={}
    if kind=="PCA":
        pca=PCA(8,svd_solver="full")
        a,b=pca.fit_transform(a),pca.transform(b)
        details["variance"]=float(sum(pca.explained_variance_ratio_))
    if kind=="MI":
        mi=mutual_info_classif(a,y,random_state=seed)
        corr=np.nan_to_num(np.abs(np.corrcoef(a,rowvar=False)))
        chosen=[]
        for i in np.argsort(-mi,kind="stable"):
            if all(corr[i,j]<=.95 for j in chosen):
                chosen.append(int(i))
            if len(chosen)==8: break
        assert len(chosen)==8
        a,b=a[:,chosen],b[:,chosen]
        details["selected"]=[features[i] for i in chosen]
    return a,b,details

def prepare(a,b,y,kind,seed,ablate):
    a,b,detail=condition(a,b,y,kind,seed)
    result={kind:(a,b,detail)}
    if kind=="Raw": return result
    scaler=MinMaxScaler((0,2*np.pi),clip=True)
    qa,qb=scaler.fit_transform(a),scaler.transform(b)
    cal,target,init=calibration(qa,y,seed)
    base_cal,_,_=calibration(a,y,seed)
    rbf_ckta=float(alignment(rbf_kernel(base_cal),target,True))
    methods={"Fixed ZZ": (None,0)}
    for name,centered in [("Centered ZZ",True)]+([("Uncentered ZZ",False)] if ablate else []):
        start=perf_counter()
        p=learn(cal,target,init,centered)
        methods[name]=(p,perf_counter()-start)
    if ablate: methods["Random ZZ"]=(init,0)
    for name,(p,fit) in methods.items():
        start=perf_counter()
        ea,eb=embeddings(qa,p),embeddings(qb,p)
        cost=(perf_counter()-start)*1000/(len(qa)+len(qb))
        ec=feature_map(cal,p)
        result[f"{kind} {name}"]=(ea,eb,{**detail,"ckta":float(alignment(ec@ec.T,target,True)),
          "rbf_ckta":rbf_ckta,"calibration_s":fit,"embed_ms":cost})
    return result

def configs(seed):
    return {
      "XGBoost":[XGBClassifier(n_estimators=200,max_depth=d,learning_rate=lr,n_jobs=2,random_state=seed,eval_metric="logloss")
                  for d,lr in ((5,.05),(3,.05),(5,.1),(7,.05))],
      "Random Forest":[RandomForestClassifier(n_estimators=150,max_depth=d,min_samples_leaf=l,n_jobs=2,random_state=seed)
                       for d,l in ((10,1),(6,1),(None,1),(10,3))],
      "RBF-SVM":[SVC(C=c,gamma=g) for c,g in ((1,"scale"),(.1,"scale"),(10,"scale"),(1,.1))]}
def scores(m,b):
    return m.decision_function(b) if isinstance(m,SVC) else m.predict_proba(b)[:,1]
def metrics(y,p,s):
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average="macro"),
      weighted_f1=f1_score(y,p,average="weighted"), class_f1=f1_score(y,p,average=None,labels=[0,1]).tolist(),
      precision=precision_score(y,p,zero_division=0), recall=recall_score(y,p),mcc=matthews_corrcoef(y,p),
      roc_auc=roc_auc_score(y,s),ap=average_precision_score(y,s), cm=confusion_matrix(y,p,labels=[0,1]).tolist())

features="mean var std len duration len_weighted gaps_squared n_peaks smooth10_n_peaks smooth20_n_peaks var_div_duration var_div_len diff_peaks diff2_peaks diff_var diff2_var kurtosis skew".split()

def main():
    df=pd.read_csv(DATA/"dataset.csv")
    train=df.train.eq(1)
    a,b=df.loc[train,features].to_numpy(),df.loc[~train,features].to_numpy()
    y,z=df.loc[train,"anomaly"].to_numpy(),df.loc[~train,"anomaly"].to_numpy()
    kinds=("Raw","PCA","MI")
    for seed in SEEDS:
        file=W/f"esa_results_{seed}.json"
        if file.exists(): continue
        candidates={}
        for it,iv in StratifiedKFold(5,shuffle=True,random_state=seed).split(a,y):
            for kind in kinds:
                for arm,(u,v,_) in prepare(a[it],a[iv],y[it],kind,seed,False).items():
                    for family,models in configs(seed).items():
                        key=(arm,family)
                        values=candidates.setdefault(key,[])
                        values.append([average_precision_score(y[iv],scores(m.fit(u,y[it]),v)) for m in models])
        rows=[]
        for kind in kinds:
            for arm,(u,v,info) in prepare(a,b,y,kind,seed,True).items():
                for family,models in configs(seed).items():
                    key=(arm,family)
                    runs=[("Default",0)]
                    if key in candidates: runs.append(("Tuned",int(np.argmax(np.mean(candidates[key],axis=0)))))
                    for protocol,choice in runs:
                        model=models[choice]
                        r0=perf_counter()
                        model.fit(u,y)
                        fit=perf_counter()-r0
                        r0=perf_counter()
                        pred,score=model.predict(v),scores(model,v)
                        score_ms=(perf_counter()-r0)*1000/len(v)
                        rows.append(dict(seed=seed,arm=arm,family=family,protocol=protocol,choice=choice,
                            fit_s=fit,score_ms=score_ms,**info,**metrics(z,pred,score)))
        file.write_text(json.dumps(rows,indent=2),encoding="utf8")
        print(seed,len(rows),flush=True)
if __name__=="__main__": main()

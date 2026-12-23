from train_esa import *
from projected_map import projected_embeddings
from train_unsw import metric7
from collections import defaultdict
import hashlib
import sys

NAMES = ("Command flooding", "Data injection", "Defence impairment", "Normal", "Storage exhaustion")
FILES = {"raw": "consolidated_dataset_raw.csv", "augmented": "noised_dataset.csv"}
HASHES = {"raw": "2a6bb7bc9856099eef468dfe7df0043718a57c6ce84328e26b1883fa560c6ca2",
          "augmented": "656fc2f23544469d8cbdca631747debc8dae7164621a2cd6740a5928cfae3c68"}
META = {"MsgId", "ApId", "SequenceCount", "TimeRadians", "Label"}
ARMS = ("Raw", "PCA", "MI", "PCA Fixed ZZ", "PCA Centered ZZ", "MI Fixed ZZ", "MI Centered ZZ")
FAMILIES = ("XGBoost", "Random Forest", "RBF-SVM")
PURGE = 20.02

def save(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.part")
    temp.write_text(json.dumps(value, indent=2), encoding="utf8")
    temp.replace(path)

def load(name):
    path = DATA / FILES[name]
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    assert digest == HASHES[name]
    df = pd.read_csv(path)
    assert df.shape == ((25000,31) if name=="raw" else (22465,23))
    assert set(df.Label.unique()) == set(range(5))
    assert np.isfinite(df.to_numpy()).all()
    df["Label"] = df.Label.astype(int)
    return df

def source_times(raw):
    seconds = np.empty(len(raw))
    for c in range(5):
        indices = np.flatnonzero(raw.Label.to_numpy()==c)
        assert (np.diff(indices)==1).all()
        radi = raw.TimeRadians.to_numpy()[indices]
        unwrapped = np.unwrap(radi)
        assert (np.diff(unwrapped)>0).all()
        seconds[indices] = (unwrapped-unwrapped[0])*86400/(2*np.pi)
    return seconds

def split_masks(y, t, boundaries):
    tr, va, te = (np.zeros(len(y),bool) for _ in range(3))
    for c, (vlow, tlow) in enumerate(boundaries):
        same=y==c
        tr |= same & (t < vlow-PURGE)
        va |= same & (t >= vlow) & (t < tlow-PURGE)
        te |= same & (t >= tlow)
        assert t[va & same].min()-t[tr & same].max() >=20
        assert t[te & same].min()-t[va & same].max() >=20
    return tr,va,te

def audit(name, raw, df):
    seconds=source_times(raw)
    raw_y=raw.Label.to_numpy()
    key=["Label","TimeRadians"]
    lookup=pd.MultiIndex.from_frame(raw[key])
    assert lookup.is_unique
    source=lookup.get_indexer(pd.MultiIndex.from_frame(df[key]))
    assert (source>=0).all() and (np.diff(source)>0).all()
    times=seconds[source]
    y=df.Label.to_numpy()
    boundaries=[tuple(seconds[np.flatnonzero(raw_y==c)[[3000,4000]]]) for c in range(5)]
    tr,va,te=split_masks(y,times,boundaries)
    features=[c for c in df if c not in META]
    counts={label:[np.bincount(y[m],minlength=5).tolist(),int(m.sum())]
            for label,m in zip(("train","validation","test"),(tr,va,te))}
    purged=~(tr|va|te)
    info=dict(name=name,sha256=HASHES[name],rows=len(df),columns=len(df.columns),predictors=features,
              counts=counts,purged=int(purged.sum()),source_map=len(source),
              gap_train_val=min(times[va & (y==c)].min()-times[tr & (y==c)].max() for c in range(5)),
              gap_val_test=min(times[te & (y==c)].min()-times[va & (y==c)].max() for c in range(5)))
    save(W/f"cucd_{name}_audit.json",info)
    split_temp = W/f"cucd_{name}_split_{os.getpid()}.npz"
    np.savez_compressed(split_temp, train=np.flatnonzero(tr), validation=np.flatnonzero(va),
                       test=np.flatnonzero(te), purged=np.flatnonzero(purged), raw_source_index=source)
    split_temp.replace(W/f"cucd_{name}_split.npz")
    return df[features].to_numpy(float),y,times,tr,va,te,features

def folds(y,t):
    for i in range(5):
        training, validation=[],[]
        for c in range(5):
            idx=np.flatnonzero(y==c)
            blocks=np.array_split(idx, 6)
            val=blocks[i+1]
            prefix=np.concatenate(blocks[:i+1])
            train=prefix[t[prefix]<t[val[0]]-PURGE]
            assert len(train)>=16 and t[val[0]]-t[train[-1]]>=20
            training.append(train)
            validation.append(val)
        yield np.sort(np.concatenate(training)),np.sort(np.concatenate(validation))

def conditioning(a,b,y,kind,seed,features):
    scaler=StandardScaler()
    x,z=scaler.fit_transform(a),scaler.transform(b)
    detail={}
    if kind=="PCA":
        pca=PCA(n_components=8,svd_solver="full")
        x,z=pca.fit_transform(x),pca.transform(z)
        detail["variance"]=float(pca.explained_variance_ratio_.sum())
    elif kind=="MI":
        active=np.flatnonzero(a.std(0)>0)
        values=x[:,active]
        mi=mutual_info_classif(values,y,random_state=seed)
        corr=np.nan_to_num(np.abs(np.corrcoef(values,rowvar=False)))
        keep=[]
        for j in np.argsort(-mi,kind="stable"):
            if all(corr[j,k]<=.95 for k in keep):
                keep.append(j)
            if len(keep)==8:
                break
        assert len(keep)==8,(kind,len(keep))
        cols=active[keep]
        x,z=x[:,cols],z[:,cols]
        detail["selected"]=[features[c] for c in cols]
    return x,z,detail

def representations(a,b,y,kind,seed,features,ablate=False,rbf_choice=0):
    x,z,detail=conditioning(a,b,y,kind,seed,features)
    yield kind,x,z,detail
    if kind=="Raw":
        return
    angle=MinMaxScaler((0,2*np.pi),clip=True)
    qa,qb=angle.fit_transform(x),angle.transform(z)
    cal,ky,initial=calibration(qa,y,seed)
    classical_cal,_,_=calibration(x,y,seed)
    gamma=.1 if rbf_choice==3 else 1/(x.shape[1]*x.var())
    rbf=float(alignment(rbf_kernel(classical_cal,gamma=gamma),ky,True))
    specs=[("Fixed ZZ",None),("Centered ZZ",True)]
    if ablate:
        specs.extend([("Random ZZ","random"),("Uncentered ZZ",False)])
    for label,target in specs:
        start=perf_counter()
        theta=initial if target=="random" else None if target is None else learn(cal,ky,initial,target)
        cal_s=perf_counter()-start if isinstance(target,bool) else 0
        cent=feature_map(cal,theta)
        ckta=float(alignment(cent@cent.T,ky,True))
        start=perf_counter()
        qtr,qte=projected_embeddings(qa,theta),projected_embeddings(qb,theta)
        embed=(perf_counter()-start)*1000/(len(qa)+len(qb))
        yield f"{kind} {label}",qtr,qte,{**detail,"ckta":ckta,"rbf_ckta":rbf,
             "delta_ckta":ckta-rbf,"calibration_s":cal_s,"embed_ms":embed}

def candidate_models(seed):
    return {
        "XGBoost":[XGBClassifier(n_estimators=200,max_depth=d,learning_rate=lr,n_jobs=3,
                                random_state=seed,eval_metric="mlogloss")
                   for d,lr in ((5,.05),(3,.05),(5,.1),(7,.05))],
        "Random Forest":[RandomForestClassifier(n_estimators=150,max_depth=d,min_samples_leaf=l,
                    n_jobs=3,random_state=seed) for d,l in ((10,1),(6,1),(None,1),(10,3))],
        "RBF-SVM":[SVC(C=c,gamma=g,cache_size=384) for c,g in ((1,"scale"),(.1,"scale"),(10,"scale"),(1,.1))]
    }

def do_tune(x,y,t,features,name):
    rv=W/f"cucd_{name}_tuning.json"
    if rv.exists():
        return json.loads(rv.read_text(encoding="utf8"))
    stats=defaultdict(list)
    for fold,(it,iv) in enumerate(folds(y,t),1):
        ck=W/f"cucd_{name}_fold_{fold}.json"
        if ck.exists():
            vals=json.loads(ck.read_text(encoding="utf8"))
        else:
            vals={}
            for kind in ("Raw","PCA","MI"):
                for arm,a,b,_ in representations(x[it],x[iv],y[it],kind,0,features):
                    for family,models in candidate_models(0).items():
                        key=f"{arm}/{family}"
                        vals[key]=[f1_score(y[iv],m.fit(a,y[it]).predict(b),average="macro") for m in models]
            save(ck,vals)
        for k,v in vals.items():
            stats[k].append(v)
        print(name,"validation fold",fold,flush=True)
    selected={k:int(np.argmax(np.mean(v,axis=0))) for k,v in stats.items()}
    save(rv,selected)
    return selected

def evaluate(name, x,y,z,w,features,choices,seeds,mode):
    for seed in seeds:
        outfile=W/f"cucd_{name}_{mode}_{seed}.json"
        if outfile.exists():
            continue
        rows=[]
        for kind in ("Raw","PCA","MI"):
            rbf_choice=choices.get(f"{kind}/RBF-SVM",0)
            for arm,a,b,detail in representations(x,z,y,kind,seed,features,ablate=mode=="default",rbf_choice=rbf_choice):
                if mode=="tuned" and arm not in ARMS:
                    continue
                for family,models in candidate_models(seed).items():
                    choice=choices.get(f"{arm}/{family}",0) if mode=="tuned" else 0
                    m=models[choice]
                    start=perf_counter()
                    m.fit(a,y)
                    fit=perf_counter()-start
                    start=perf_counter()
                    pred=m.predict(b)
                    scores=m.decision_function(b) if isinstance(m,SVC) else m.predict_proba(b)
                    ms=(perf_counter()-start)*1000/len(w)
                    result=metric7(w,pred,scores)
                    result.update(name=name,seed=seed,arm=arm,family=family,protocol=mode,choice=choice,fit_s=fit,score_ms=ms,**detail)
                    rows.append(result)
        save(outfile,rows)
        print(name,mode,seed,len(rows),flush=True)

if __name__=="__main__":
    name=sys.argv[1]
    raw=load("raw")
    df=raw if name=="raw" else load(name)
    x,y,t,tr,va,te,cols=audit(name,raw,df)
    print(name,"rows",int(tr.sum()),int(va.sum()),int(te.sum()),flush=True)
    args=(name,x[tr],y[tr],x[te],y[te],cols)
    if sys.argv[2]=="default":
        evaluate(*args,{},SEEDS,"default")
    else:
        choices=do_tune(x[tr],y[tr],t[tr],cols,name)
        evaluate(*args,choices,SEEDS,"tuned")

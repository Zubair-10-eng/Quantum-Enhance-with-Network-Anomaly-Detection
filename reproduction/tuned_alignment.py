from train_esa import *
df=pd.read_csv(DATA/"dataset.csv")
train=df.train.eq(1)
x=df.loc[train,features].to_numpy()
y=df.loc[train,"anomaly"].to_numpy()
for seed in SEEDS:
    file=W/f"esa_results_{seed}.json"
    rows=json.loads(file.read_text(encoding="utf8"))
    for kind in ("PCA","MI"):
        svm=next(r for r in rows if r["arm"]==kind and r["protocol"]=="Tuned" and r["family"]=="RBF-SVM")
        a,_,_=condition(x,x,y,kind,seed)
        cal,ky,_=calibration(a,y,seed)
        gamma=.1 if svm["choice"]==3 else 1/(a.shape[1]*a.var())
        value=float(alignment(rbf_kernel(cal,gamma=gamma),ky,True))
        for r in rows:
            if r["arm"].startswith(kind+" ") and "ckta" in r:
                r["tuned_rbf_ckta"]=value
                r["tuned_rbf_gamma"]=gamma
    file.with_suffix(".part").write_text(json.dumps(rows,indent=2),encoding="utf8")
    file.with_suffix(".part").replace(file)

from train_unsw import *
import sys

def subset(source, seed):
    d=source[["Timestamp","Attack_Type","Attack_Timeline_ID"]].copy()
    d["row"]=np.arange(len(d))
    d=d.sort_values(["Timestamp","row"],kind="stable")
    normal=d.Attack_Type.eq("normal")
    kind=normal.ne(normal.shift()).cumsum().map(lambda i:f"normal-{i}")
    d["block"]=np.where(normal,kind,"attack-"+d.Attack_Timeline_ID.astype(str))
    rng=np.random.default_rng(seed)
    subset=[]
    for label,rows in d.groupby("Attack_Type",sort=True):
        blocks=[g.row.to_numpy() for _,g in rows.groupby("block",sort=True)]
        target=round(25000*len(rows)/len(source))
        n=0
        for j in rng.permutation(len(blocks)):
            block=blocks[j]
            if n+len(block)>target and n>0: continue
            subset.append(block)
            n+=len(block)
            if n>=target: break
    return np.sort(np.concatenate(subset))

def main():
    df=pd.read_csv(CSV,usecols=ALL+META,low_memory=False)
    df=df.loc[df.Satellite_ID.isin(["Satellite1","Satellite2"])].copy()
    df[ALL]=df[ALL].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    classes=sorted(df.Attack_Type.unique())
    src=sys.argv[1]
    source=df[df.Satellite_ID.eq(src)]
    target=df[~df.Satellite_ID.eq(src)]
    dst=target.Satellite_ID.iloc[0]
    y=source.Attack_Type.map({c:i for i,c in enumerate(classes)}).to_numpy()
    z=target.Attack_Type.map({c:i for i,c in enumerate(classes)}).to_numpy()
    a,b,_=prepare_unsw(source[ALL].to_numpy(),target[ALL].to_numpy(),y,"Raw",0)
    seeds = (0,) if src == "Satellite1" else (0, 42, 123, 2026)
    for seed in seeds:
        path=W/f"unsw_{src}_RawSVM_{seed}.json"
        if path.exists(): continue
        rows=subset(source,seed)
        m=SVC(C=1,gamma="scale",decision_function_shape="ovr",cache_size=750)
        t=perf_counter()
        m.fit(a[rows],y[rows])
        fit=perf_counter()-t
        t=perf_counter()
        raw=m.decision_function(b)
        pred=m.predict(b)
        ms=(perf_counter()-t)*1000/len(b)
        result=dict(source=src,target=dst,seed=seed,arm="Raw",family="RBF-SVM",protocol="Default",
                    fit_s=fit,score_ms=ms,svm_rows=len(rows),**metric7(z,pred,raw))
        temporary=path.with_suffix(".part")
        temporary.write_text(json.dumps([result],indent=2),encoding="utf8")
        temporary.replace(path)
        print(path,len(rows),flush=True)
if __name__=="__main__": main()

from train_cucd import *

def noisy_pca(x,z,y,labels,cols):
    a,b,_=conditioning(x,z,y,"PCA",0,cols)
    probabilities=(0,.05,.10,.20,.30,.50,.70)
    for seed in SEEDS:
        outfile=W/f"cucd_raw_gaussian_{seed}.json"
        if outfile.exists():
            continue
        scaler=MinMaxScaler((0,2*np.pi),clip=False)
        qa=scaler.fit_transform(a)
        cal,target,init=calibration(qa,y,seed)
        params=learn(cal,target,init,True)
        arms={"PCA": a,"PCA Fixed ZZ": projected_embeddings(qa,None),
              "PCA Centered ZZ": projected_embeddings(qa,params)}
        models={arm:{family:choices[0].fit(arr,y) for family,choices in candidate_models(seed).items()}
                for arm,arr in arms.items()}
        rng=np.random.default_rng(seed)
        rows=[]
        for rho in probabilities:
            perturbed=b+rng.normal(0,rho,b.shape)*b.std(0)
            qb=scaler.transform(perturbed)
            tests={"PCA":perturbed,"PCA Fixed ZZ":projected_embeddings(qb,None),
                   "PCA Centered ZZ":projected_embeddings(qb,params)}
            for arm,arr in tests.items():
                for family,model in models[arm].items():
                    pred=model.predict(arr)
                    rows.append(dict(seed=seed,rho=rho,arm=arm,family=family,
                                     accuracy=accuracy_score(labels,pred),
                                     macro_f1=f1_score(labels,pred,average="macro")))
        save(outfile,rows)
        print("CuCD-ID raw Gaussian",seed,len(rows),flush=True)

if __name__=="__main__":
    df=load("raw")
    split=np.load(W/"cucd_raw_split.npz")
    cols=[c for c in df if c not in META]
    values=df[cols].to_numpy(float)
    classes=df.Label.to_numpy()
    train,test=split["train"],split["test"]
    noisy_pca(values[train],values[test],classes[train],classes[test],cols)

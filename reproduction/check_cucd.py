from train_cucd import *
raw=load("raw")
rt=source_times(raw)
raw_assigned=None
for variant in FILES:
    data=load(variant)
    split=np.load(W/f"cucd_{variant}_split.npz")
    source=split["raw_source_index"]
    y=data.Label.to_numpy()
    t=rt[source]
    indices=[split[k] for k in ("train","validation","test","purged")]
    assert np.array_equal(np.sort(np.concatenate(indices)),np.arange(len(data)))
    for i in range(5):
        for j in range(2):
            left,right=(q[y[q]==i] for q in indices[j:j+2])
            assert t[right].min()-t[left].max()>=20
    assignment=np.full(len(data),-1)
    for j,q in enumerate(indices):
        assignment[q]=j
    if raw_assigned is None:
        raw_assigned=assignment
    else:
        assert np.array_equal(raw_assigned[source],assignment)
    ytest=y[indices[2]]
    class_support=np.bincount(ytest,minlength=5)
    expected_arms=set(ARMS)
    for protocol in ("default","tuned"):
        for seed in SEEDS:
            inp=W/f"cucd_{variant}_{protocol}_{seed}.json"
            if "--allow-pending" in sys.argv and not inp.exists():
                continue
            experiment=json.loads(inp.read_text(encoding="utf8"))
            principal=[r for r in experiment if r["arm"] in expected_arms]
            assert {(r["arm"],r["family"]) for r in principal}=={(a,f) for a in ARMS for f in FAMILIES}
            assert len(principal)==21 and len(experiment)==(33 if protocol=="default" else 21)
            for row in experiment:
                cm=np.asarray(row["cm"])
                assert np.array_equal(cm.sum(1),class_support)
                assert np.isclose(np.trace(cm)/cm.sum(),row["accuracy"])
                assert np.isclose(np.mean(row["class_f1"]),row["macro_f1"])
                for key in ("accuracy","macro_f1","weighted_f1","precision","recall","ap","roc_auc"):
                    assert 0<=row[key]<=1
                assert -1<=row["mcc"]<=1
    print(variant,len(ytest),class_support.tolist(),"split and metrics verified")
for seed in SEEDS:
    inp=W/f"cucd_raw_gaussian_{seed}.json"
    if "--allow-pending" in sys.argv and not inp.exists(): continue
    rr=json.loads(inp.read_text(encoding="utf8"))
    assert len(rr)==63
    assert {x["rho"] for x in rr}=={0,.05,.10,.20,.30,.50,.70}
    assert all(0<=r["macro_f1"]<=1 for r in rr)
print("Gaussian metrics verified.")

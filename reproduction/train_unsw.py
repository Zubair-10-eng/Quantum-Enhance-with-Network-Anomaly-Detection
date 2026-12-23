from train_esa import *
import hashlib
from projected_map import projected_embeddings
from sklearn.impute import SimpleImputer

CSV=DATA/"UNSW_IoTSAT.csv"
HW="Shunt_Voltage_V Current_A Power_W Mag_X_uT Mag_Y_uT Mag_Z_uT Proximity Ambient_Light_Lux Magnetic_Magnitude_uT Power_Density Light_Proximity_Ratio Power_Magnetic_Ratio".split()
ORB="Latitude Longitude Altitude_m Velocity_North_ms Velocity_East_ms Velocity_Up_ms Speed_ms Distance_From_Origin Velocity_Bearing_deg".split()
RF="RF_CRC_Errors RF_Sync_Word_Detections RF_Signal_Strength_dBm RF_SNR_dB RF_Bit_Error_Rate RF_Packet_Error_Rate RF_Throughput_bps RF_Frequency_Offset_Hz RF_Doppler_Shift_Hz RF_Constellation_Error".split()
ALL=HW+ORB+RF
META="Timestamp Satellite_ID Attack_Flag Attack_Type Attack_Timeline_ID".split()

def prepare_unsw(a,b,y,kind,seed):
    imp=SimpleImputer(strategy="median")
    a,b=imp.fit_transform(a),imp.transform(b)
    s=StandardScaler()
    a,b=s.fit_transform(a),s.transform(b)
    detail={}
    if kind=="PCA":
        pca=PCA(8,svd_solver="full")
        a,b=pca.fit_transform(a),pca.transform(b)
        detail["variance"]=float(sum(pca.explained_variance_ratio_))
    if kind in ("RF","Mix"):
        sub=[(range(21,31),8)] if kind=="RF" else [(range(21,31),4),(range(0,12),2),(range(12,21),2)]
        mi=mutual_info_classif(a,y,random_state=seed,n_jobs=2)
        g=[sorted(columns,key=lambda i:-mi[i])[:n] for columns,n in sub]
        chosen=g[0] if kind=="RF" else [g[0][0],g[1][0],g[0][1],g[2][0],g[0][2],g[1][1],g[0][3],g[2][1]]
        a,b=a[:,chosen],b[:,chosen]
        detail["selected"]=[ALL[i] for i in chosen]
    return a,b,detail

def metric7(y,p,s):
    n=s.shape[1]
    yy=np.eye(n,dtype=int)[y]
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average="macro"),
      weighted_f1=f1_score(y,p,average="weighted"), class_f1=f1_score(y,p,average=None,labels=np.arange(n)).tolist(),
      precision=precision_score(y,p,average="macro",zero_division=0), recall=recall_score(y,p,average="macro"),mcc=matthews_corrcoef(y,p),
      roc_auc=roc_auc_score(yy,s,average="macro"),ap=average_precision_score(yy,s,average="macro"),
      cm=confusion_matrix(y,p,labels=np.arange(n)).tolist())

def report_runs(satellites):
    for kind in ("Raw", "PCA"):
        for source in satellites:
            yield kind, source, SEEDS if kind == "Raw" else (0,)


def main_unsw():
    df=pd.read_csv(CSV,usecols=ALL+META,low_memory=False)
    df[ALL]=df[ALL].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)
    df["Attack_Type"]=df["Attack_Type"].fillna("Normal").str.strip()
    print(df.groupby(["Satellite_ID","Attack_Type"]).size().to_string(),flush=True)
    rejected=int((~df.Satellite_ID.isin(["Satellite1","Satellite2"])).sum())
    df=df[df.Satellite_ID.isin(["Satellite1","Satellite2"])].copy()
    classes=sorted(df.Attack_Type.unique())
    sats=sorted(df.Satellite_ID.unique())
    assert len(classes)==7 and len(sats)==2
    info=dict(sha256=hashlib.file_digest(CSV.open("rb"),"sha256").hexdigest(),counts={str(s):df[df.Satellite_ID.eq(s)].Attack_Type.value_counts().to_dict() for s in sats},classes=classes,
              missing_features={k:int(v) for k,v in df[ALL].isna().sum().items() if v},rows=len(df), rejected=rejected)
    (W/"unsw_audit.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    y=df.Attack_Type.map({c:i for i,c in enumerate(classes)}).to_numpy()
    for kind, source_name, seeds in report_runs(sats):
        direction = (source_name, next(sat for sat in sats if sat != source_name))
        source=df.Satellite_ID.eq(direction[0]).to_numpy()
        target=df.Satellite_ID.eq(direction[1]).to_numpy()
        assert not (source&target).any()
        ya,yb=y[source],y[target]
        aa,bb=df.loc[source,ALL].to_numpy(),df.loc[target,ALL].to_numpy()
        for seed in seeds:
            path=W/f"unsw_{direction[0]}_{kind}_{seed}.json"
            if path.exists(): continue
            a,b,details=prepare_unsw(aa,bb,ya,kind,seed)
            arms={kind:(a,b,details)}
            if kind!="Raw":
                angle=MinMaxScaler((0,2*np.pi),clip=True)
                qa,qb=angle.fit_transform(a),angle.transform(b)
                cx,cy,init=calibration(qa,ya,seed)
                plain,_,_=calibration(a,ya,seed)
                rbf=float(alignment(rbf_kernel(plain),cy,True))
                start=perf_counter()
                p=learn(cx,cy,init,True)
                train_s=perf_counter()-start
                for label,par in [("Fixed ZZ",None),("Centered ZZ",p)]:
                    start=perf_counter()
                    u,v=projected_embeddings(qa,par),projected_embeddings(qb,par)
                    ms=(perf_counter()-start)*1000/(len(qa)+len(qb))
                    e=feature_map(cx,par)
                    arms[f"{kind} {label}"]=(u,v,{**details,"ckta":float(alignment(e@e.T,cy,True)),
                                              "rbf_ckta":rbf,"calibration_s":train_s if par is not None else 0,
                                              "embed_ms":ms})
            rows=[]
            for arm,(u,v,detail) in arms.items():
                models=[("XGBoost",XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.05,n_jobs=3,random_state=seed)),
                        ("Random Forest",RandomForestClassifier(n_estimators=150,max_depth=10,n_jobs=3,random_state=seed))]
                for family,m in models:
                    start=perf_counter()
                    m.fit(u,ya)
                    fit=perf_counter()-start
                    start=perf_counter()
                    p,s=m.predict(v),m.predict_proba(v)
                    ms=(perf_counter()-start)*1000/len(yb)
                    rows.append(dict(source=direction[0],target=direction[1],seed=seed,arm=arm,family=family,
                                     protocol="Default",fit_s=fit,score_ms=ms,**detail,**metric7(yb,p,s)))
            path.with_suffix(".part").write_text(json.dumps(rows,indent=2),encoding="utf8")
            path.with_suffix(".part").replace(path)
            print(path,len(rows),flush=True)
if __name__=="__main__":
    main_unsw()

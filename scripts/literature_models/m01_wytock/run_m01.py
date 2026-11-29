"""M01: Wytock-inspired supervised eigengene features, not exact MI-POGUE.
Run from repo root. Outer and inner folds group by Experiment.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from splits import load_data, split_indices
from model import BilinearALS

MODES = ("raw_als", "pca_als", "selected_als", "pca_knn", "selected_knn")
DIMS = (5, 9, 20)

def features(x, xt, y, groups, mode, n):
    # Fit only on training rows, including every inner validation split.
    fill = np.nan_to_num(np.nanmean(x, axis=0))
    x = np.where(np.isnan(x), fill, x)
    xt = np.where(np.isnan(xt), fill, xt)
    if mode == "raw_als":
        return x, xt, np.arange(x.shape[1])
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1e-12, sd, 1.)
    z, zt = (x-mu)/sd, (xt-mu)/sd
    p = PCA(n_components=min(50, len(x)-1, x.shape[1]), svd_solver="randomized", random_state=0)
    a, b = p.fit_transform(z), p.transform(zt)
    # Rank PCs by association with log growth at the experiment level.
    if mode.startswith("selected"):
        frame = pd.DataFrame(a).assign(group=groups, target=np.log(y))
        agg = frame.groupby("group").mean()
        ac = agg.iloc[:,:-1].to_numpy(copy=True)
        ac -= ac.mean(0)
        t = agg.target.to_numpy().copy()
        t -= t.mean()
        score = np.abs(ac.T @ t)/(np.linalg.norm(ac,axis=0)*np.linalg.norm(t)+1e-12)
        ids = np.argsort(-score, kind="stable")[:n]
    else:
        ids = np.arange(min(n,a.shape[1]))
    return a[:,ids], b[:,ids], ids

def predict(d,tr,te,mode,n,param):
    groups = d.info["Experiment"].to_numpy()
    a,b,ids = features(d.X[tr],d.X[te],d.y[tr],groups[tr],mode,n)
    if mode.endswith("als"):
        model = BilinearALS(k=1,lam_g=param,lam_e=1.,n_iter=50,seed=0)
        pred = model.fit(a,d.Y[tr],d.y[tr]).predict(b,d.Y[te])
    else:
        # One neighbor per independent experiment; average replicate features.
        ag = pd.DataFrame(a).assign(group=groups[tr],target=np.log(d.y[tr])).groupby("group").mean()
        model = KNeighborsRegressor(n_neighbors=min(int(param),len(ag)),weights="distance")
        pred = np.exp(model.fit(ag.iloc[:,:-1].to_numpy(),ag.target).predict(b))
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    return pred, ids

def group_mae(y,p,g):
    return float(pd.DataFrame({"g":g,"error":np.abs(y-p)}).groupby("g").error.mean().mean())

def run(d,out,scheme):
    groups=d.info["Experiment"].to_numpy()
    if not np.isfinite(d.y).all() or np.any(d.y<=0):
        raise ValueError("Positive finite growth required for log target")
    rows,choices=[],[]
    for fold,(tr,te) in enumerate(split_indices(d,scheme)):
        assert not set(groups[tr]) & set(groups[te])
        inner=list(GroupKFold(3).split(d.X[tr],d.y[tr],groups[tr]))
        preds={"baseline":np.full(len(te),np.exp(np.log(d.y[tr]).mean()))}
        for mode in MODES:
            candidates=[(n,p) for n in ((0,) if mode=="raw_als" else DIMS)
                        for p in ((1.,10.,100.) if mode.endswith("als") else (1,3,5))]
            scores=[]
            for n,p in candidates:
                ip=np.empty(len(tr))
                for i,j in inner:
                    ip[j],_=predict(d,tr[i],tr[j],mode,n,p)
                scores.append(group_mae(d.y[tr],ip,groups[tr]))
            best=int(np.argmin(scores))
            n,p=candidates[best]
            preds[mode],ids=predict(d,tr,te,mode,n,p)
            choices.append(dict(fold=fold,model=mode,dimensions=n,parameter=p,
                                inner_mae=scores[best],components=";".join(map(str,ids)) if n else "all"))
        for mode,p in preds.items():
            for idx,val in zip(te,p):
                rows.append(dict(row=int(idx),experiment=groups[idx],fold=fold,
                                 lab=d.info.iloc[idx]["GEO.accession"],model=mode,
                                 actual=d.y[idx],predicted=val))
        print(f"Fold {fold} complete",flush=True)
    r=pd.DataFrame(rows)
    r["abs_error"]=abs(r.actual-r.predicted)
    if scheme=="group10":
        assert r.groupby("model").row.nunique().eq(len(d.y)).all()
        assert not r.duplicated(["model","row"]).any()
    ag=r.groupby(["model","experiment"],as_index=False).agg(
        actual=("actual","mean"),predicted=("predicted","mean"),abs_error=("abs_error","mean"))
    summary=[]
    for mode,g in ag.groupby("model"):
        slow=g.actual<.25
        summary.append(dict(model=mode,n_experiments=len(g),mae=g.abs_error.mean(),
                            correlation=g.actual.corr(g.predicted) if g.predicted.std()>1e-12 else np.nan,
                            slow_n=int(slow.sum()),slow_mae=g.loc[slow,"abs_error"].mean()))
    s=pd.DataFrame(summary)
    s["mae_minus_baseline"]=s.mae-float(s.loc[s.model=="baseline","mae"].iloc[0])
    out.mkdir(parents=True,exist_ok=True)
    r.to_csv(out/"predictions.csv",index=False)
    ag.to_csv(out/"experiment_predictions.csv",index=False)
    pd.DataFrame(choices).to_csv(out/"selected_parameters.csv",index=False)
    s.to_csv(out/"summary.csv",index=False)
    print(s.to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["baumstark","mg1655"],default="baumstark")
    p.add_argument("--scheme",choices=["group10","split80"],default="group10")
    p.add_argument("--data",type=Path,default=ROOT/"data/Merged_Data_5.csv")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    out=a.out or ROOT/"results/literature_models/m01_wytock"/a.dataset/a.scheme
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new --out directory: {out}")
    with threadpool_limits(limits=1):
        run(load_data(a.dataset,a.data),out,a.scheme)

if __name__=="__main__":
    main()

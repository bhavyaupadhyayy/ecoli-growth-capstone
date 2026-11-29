#!/usr/bin/env python3
"""Matched-size cross-lab and grouped within-Baumstark diagnostics. No model fitting."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances, cosine_distances
from scipy.stats import wasserstein_distance, ks_2samp
from threadpoolctl import threadpool_limits
from baumstark_difficulty import aggregate, nearest
import matplotlib.pyplot as plt


def measure(A,B,pcs=20):
    if len(A)<3 or len(B)<1 or not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('Need at least 3 finite training experiments and 1 finite test experiment')
    mu,sd=A.mean(0),A.std(0); active=sd>1e-12
    if not active.any(): raise ValueError('No variable training genes')
    Z=(A[:,active]-mu[active])/sd[active]; Q=(B[:,active]-mu[active])/sd[active]
    p=PCA(n_components=min(pcs,len(A)-1,Z.shape[1]),svd_solver='randomized',random_state=0)
    p.fit(Z); P,R=p.transform(Z),p.transform(Q)
    metrics={'rms':(Z,Q,lambda a,b:euclidean_distances(a,b)/np.sqrt(Z.shape[1])), 'pca':(P,R,euclidean_distances),'cosine':(Z,Q,cosine_distances)}
    summary={'n_train':len(A),'n_test':len(B),'n_variable_genes':int(active.sum()),'pca_variance':p.explained_variance_ratio_.sum()}; detail={}
    for name,(a,b,fn) in metrics.items():
        d=nearest(b,a,fn); ref=nearest(a,a,fn,True); med=np.median(ref); threshold=np.quantile(ref,.95)
        detail[name+'_distance']=d; detail[name+'_above_p95']=d>threshold
        summary.update({name+'_test_median':np.median(d),name+'_train_loo_median':med,name+'_ratio':np.median(d)/med if med>1e-12 else np.nan,name+'_fraction_above_p95':np.mean(d>threshold)})
    lo,hi=A.min(0),A.max(0); tol=1e-10*np.maximum(1,np.maximum(abs(lo),abs(hi)))
    outside=(B<lo-tol)|(B>hi+tol)
    detail['outside_count']=outside.sum(1); detail['outside_fraction']=outside.mean(1)
    summary.update(outside_fraction=outside.mean(),outside_any_fraction=outside.any(1).mean(),outside_count_median=np.median(outside.sum(1)))
    return summary,pd.DataFrame(detail)


def growth(t,y):
    return dict(growth_train_mean=t.mean(),growth_test_mean=y.mean(),growth_mean_shift=y.mean()-t.mean(),growth_wasserstein=wasserstein_distance(t,y),growth_ks=ks_2samp(t,y).statistic,growth_outside_fraction=np.mean((y<t.min())|(y>t.max())))


def matched(meta,X,n_train,repeats,seed,pcs):
    rows=[]
    for lab in sorted(meta.lab.unique()):
        te=np.flatnonzero(meta.lab.eq(lab)); pool=np.flatnonzero(~meta.lab.eq(lab))
        if len(pool)<n_train: raise ValueError(f'{lab}: only {len(pool)} available training experiments')
        for r in range(repeats):
            rng=np.random.default_rng(np.random.SeedSequence([seed,r]))
            tr=rng.choice(pool,n_train,replace=False) if len(pool)>n_train else pool
            s,_=measure(X[tr],X[te],pcs)
            rows.append(dict(lab=lab,repeat=r,available_train=len(pool),**s,**growth(meta.growth.to_numpy()[tr],meta.growth.to_numpy()[te])))
    return pd.DataFrame(rows)


def take(data,ix):
    return SimpleNamespace(info=data.info.iloc[ix].reset_index(drop=True),X=data.X[ix],y=data.y[ix])


def within(data,folds,pcs):
    rows=[]; details=[]
    for fold,(tr,te) in enumerate(folds):
        if set(data.info.iloc[tr].Experiment)&set(data.info.iloc[te].Experiment): raise ValueError('Experiment leakage')
        mt,A=aggregate(take(data,tr)); me,B=aggregate(take(data,te))
        s,d=measure(A,B,pcs)
        rows.append(dict(fold=fold,**s,**growth(mt.growth.to_numpy(),me.growth.to_numpy())))
        details.append(pd.concat([me.reset_index(drop=True),d],axis=1).assign(fold=fold))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def plot_matched(df,out):
    for col,label in [('rms_ratio','Standardized nearest-distance ratio'),('pca_ratio','PCA nearest-distance ratio'),('cosine_ratio','Cosine nearest-distance ratio'),('outside_fraction','Fraction of gene values outside training range'),('growth_wasserstein','Growth Wasserstein distance (1/h)')]:
        groups=list(df.groupby('lab',sort=True)); fig,ax=plt.subplots(figsize=(10,6)); ax.boxplot([g[col].dropna().values for _,g in groups],vert=False); ax.set_yticks(range(1,len(groups)+1),['Baumstark' if l.startswith('Baum') else l for l,_ in groups]); ax.set_xlabel(label); ax.set_title('Matched training size: variation across training draws'); fig.tight_layout(); fig.savefig(out/f'matched_{col}.png',dpi=160); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path); p.add_argument('--out',type=Path,default=Path('results/baumstark_followup')); p.add_argument('--repeats',type=int,default=50); p.add_argument('--train-size',type=int); p.add_argument('--seed',type=int,default=0); p.add_argument('--pcs',type=int,default=20); args=p.parse_args()
    if args.repeats<1 or args.pcs<1 or args.seed<0 or (args.train_size is not None and args.train_size<3): p.error('Invalid numeric arguments')
    if args.out.exists() and any(args.out.iterdir()): p.error('Output directory is not empty; choose a new --out')
    from splits import load_data, split_indices
    kwargs={'path':args.data} if args.data else {}
    data=load_data('mg1655',**kwargs); meta,X=aggregate(data)
    if not meta.lab.str.startswith('Baum').any(): raise ValueError('No Baumstark data in MG1655')
    n=args.train_size or len(meta)-int(meta.lab.value_counts().max())
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        print(f'Matched cross-lab: {n} training experiments, {args.repeats} draws per lab',flush=True)
        m=matched(meta,X,n,args.repeats,args.seed,args.pcs); m.to_csv(args.out/'matched_runs.csv',index=False)
        cols=['rms_ratio','pca_ratio','cosine_ratio','rms_test_median','rms_fraction_above_p95','outside_fraction','outside_any_fraction','outside_count_median','growth_wasserstein','growth_mean_shift','growth_ks','growth_outside_fraction']
        report=[]
        for lab,g in m.groupby('lab'):
            row={'lab':lab,'n_train':n,'n_test':int(g.n_test.iloc[0]),'available_train':int(g.available_train.iloc[0])}
            for c in cols:
                for q,tag in [(0.05,'p05'),(.5,'median'),(.95,'p95')]: row[c+'_'+tag]=g[c].quantile(q)
            report.append(row)
        summary=pd.DataFrame(report); summary.to_csv(args.out/'matched_summary.csv',index=False)
        plot_matched(m,args.out)
        print(summary[['lab','n_test','rms_ratio_median','pca_ratio_median','outside_fraction_median']].to_string(index=False),flush=True)
        print('Within Baumstark: original group10 splits',flush=True)
        b=load_data('baumstark',**kwargs); f,d=within(b,split_indices(b,'group10'),args.pcs)
        f.to_csv(args.out/'within_fold_summary.csv',index=False); d.to_csv(args.out/'within_experiments.csv',index=False)
        pooled={'n_experiments':len(d),'outside_fraction':float(d.outside_fraction.mean()),'outside_any_fraction':float((d.outside_count>0).mean()),'median_outside_count':float(d.outside_count.median())}
        for name in ['rms','pca','cosine']: pooled[name+'_fraction_above_p95']=float(d[name+'_above_p95'].mean()); pooled[name+'_median_fold_ratio']=float(f[name+'_ratio'].median())
        pd.DataFrame([pooled]).to_csv(args.out/'within_pooled.csv',index=False)
        fig,ax=plt.subplots(figsize=(9,4)); ax.bar(f.fold,f.rms_ratio); ax.axhline(1,ls='--'); ax.set(xlabel='Grouped fold',ylabel='Median standardized distance ratio',title='Within Baumstark: held-out experiment coverage'); fig.tight_layout(); fig.savefig(args.out/'within_distance.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4)); ax.hist(d.outside_count,bins=20); ax.set(xlabel='Out-of-range genes per held-out experiment',ylabel='Experiments',title='Within Baumstark: expression coverage'); fig.tight_layout(); fig.savefig(args.out/'within_ranges.png',dpi=160); plt.close(fig)
        print(pd.DataFrame([pooled]).to_string(index=False))
    (args.out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2)); print('Saved:',args.out)

if __name__=='__main__': main()

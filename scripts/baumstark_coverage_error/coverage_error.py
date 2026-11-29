#!/usr/bin/env python3
"""Join Baumstark group10 coverage to Week 8 saved OOF predictions; no refitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['rms_distance','pca_distance','cosine_distance','outside_count']

def join(coverage,pred):
    c=coverage.copy(); p=pred.copy()
    if c.experiment.duplicated().any() or p.row.duplicated().any(): raise ValueError('Duplicate identifiers')
    if set(c.experiment)!=set(p.experiment): raise ValueError('Experiment sets differ')
    models=[x for x in p if x=='baseline' or x.startswith(('ridge,','ALS,','EBM,'))]
    if 'baseline' not in models or len(models)<2: raise ValueError('Missing model predictions')
    if not np.isfinite(p[['actual']+models].to_numpy(float)).all() or (p.actual<=0).any(): raise ValueError('Invalid predictions or growth')
    if not np.isfinite(c[METRICS+['growth']].to_numpy(float)).all(): raise ValueError('Invalid coverage data')
    a=p.groupby('experiment').actual.agg(['mean','size']); q=c.set_index('experiment').loc[a.index]
    if not np.allclose(a['mean'],q.growth,rtol=0,atol=1e-9) or not np.array_equal(a['size'],q.n_repeats): raise ValueError('Growth or replicate counts differ')
    p=p.merge(c,on='experiment',validate='many_to_one')
    for f,g in p.groupby('fold'):
        expected=np.exp(np.log(p.loc[p.fold!=f,'actual']).mean())
        if not np.allclose(g.baseline,expected,rtol=0,atol=1e-8): raise ValueError(f'Fold {f}: saved baseline differs from expected training geometric mean')
    rows=[]
    for m in models:
        z=p.assign(error=(p[m]-p.actual).abs(),signed=p[m]-p.actual,prediction=p[m],baseline_error=(p.baseline-p.actual).abs())
        e=z.groupby('experiment')[['error','signed','prediction','baseline_error']].mean().reset_index().merge(c,on='experiment',validate='one_to_one')
        e['excess_error']=e.error-e.baseline_error; e['model']=m; e['slow']=e.growth<.25; rows.append(e)
    return pd.concat(rows,ignore_index=True)

def analyze(d,out):
    rows=[]; slow=[]; groups=[]
    for model,g in d.groupby('model',sort=False):
        for metric in METRICS:
            for target in ['error','excess_error']:
                if model=='baseline' and target=='excess_error': continue
                x,y=g[metric],g[target]; rho=spearmanr(x,y).statistic; r=pearsonr(x,y).statistic if x.nunique()>1 and y.nunique()>1 else np.nan
                rows.append(dict(model=model,metric=metric,target=target,n=len(g),spearman=rho,pearson=r))
            lo,hi=g[metric].quantile([.25,.75]); low=g[g[metric]<=lo]; high=g[g[metric]>=hi]
            groups.append(dict(model=model,metric=metric,low_n=len(low),high_n=len(high),low_mae=low.error.mean(),high_mae=high.error.mean(),difference=high.error.mean()-low.error.mean()))
        for is_slow,h in g.groupby('slow'):
            slow.append(dict(model=model,slow=is_slow,n=len(h),mae=h.error.mean(),mean_actual=h.growth.mean(),mean_predicted=h.prediction.mean(),bias=h.signed.mean()))
    r=pd.DataFrame(rows); r.to_csv(out/'correlations.csv',index=False); pd.DataFrame(slow).to_csv(out/'growth_groups.csv',index=False); pd.DataFrame(groups).to_csv(out/'coverage_quartiles.csv',index=False); d.to_csv(out/'joined_experiments.csv',index=False)
    for target in ['error','excess_error']:
        p=r[r.target==target].pivot(index='model',columns='metric',values='spearman').reindex(columns=METRICS)
        fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(p,cmap='coolwarm',vmin=-1,vmax=1,aspect='auto'); ax.set_xticks(range(4),['Euclidean','PCA','Cosine','Out-of-range']); ax.set_yticks(range(len(p)),p.index)
        for i in range(len(p)):
            for j in range(4): ax.text(j,i,f'{p.iloc[i,j]:.2f}',ha='center',va='center')
        fig.colorbar(im,ax=ax,label='Spearman correlation'); ax.set_title('Coverage vs '+target.replace('_',' ')); fig.tight_layout(); fig.savefig(out/f'{target}_correlations.png',dpi=160); plt.close(fig)
    for m in ['ridge, all genes','ALS, all genes','EBM, 50 genes']:
        g=d[d.model==m]
        if g.empty: continue
        fig,axs=plt.subplots(2,2,figsize=(10,7));
        for ax,k in zip(axs.flat,METRICS):
            for slow,h in g.groupby('slow'): ax.scatter(h[k],h.error,label='Growth < 0.25' if slow else 'Other',alpha=.75)
            ax.set(xlabel=k.replace('_',' '),ylabel='Mean replicate absolute error (1/h)'); ax.legend(fontsize=8)
        fig.suptitle(m); fig.tight_layout(); fig.savefig(out/(m.replace(',','').replace(' ','_')+'.png'),dpi=160); plt.close(fig)
    print(r[r.target=='error'].pivot(index='model',columns='metric',values='spearman').round(3).to_string()); print('Saved:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--coverage',type=Path,default=Path('results/baumstark_followup/within_experiments.csv')); p.add_argument('--predictions',type=Path,default=Path('results/week8/oof_predictions.csv')); p.add_argument('--out',type=Path,default=Path('results/baumstark_coverage_error')); a=p.parse_args(); d=join(pd.read_csv(a.coverage),pd.read_csv(a.predictions));
    if a.out.exists() and any(a.out.iterdir()): p.error('Output directory is not empty')
    a.out.mkdir(parents=True,exist_ok=True); analyze(d,a.out)
if __name__=='__main__': main()

"""Data-only, experiment-level leave-one-lab-out diagnostics for MG1655."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances, cosine_distances
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def aggregate(data):
    info = data.info.reset_index(drop=True)
    if info[['GEO.accession','Experiment']].isna().any().any():
        raise ValueError('Missing lab or experiment identifiers')
    records, vectors = [], []
    for (lab, exp), idx in info.groupby(['GEO.accession','Experiment'], sort=False).indices.items():
        ix = np.asarray(idx)
        records.append(dict(lab=str(lab), experiment=str(exp), n_repeats=len(ix), growth=float(np.mean(data.y[ix]))))
        vectors.append(np.mean(data.X[ix], axis=0))
    meta = pd.DataFrame(records)
    X = np.asarray(vectors, dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(meta.growth).all():
        raise ValueError('Non-finite input: inspect missing values before running')
    return meta, X


def nearest(A, B, metric, self_compare=False):
    D = metric(A,B)
    if self_compare: np.fill_diagonal(D, np.inf)
    return D.min(axis=1)


def diagnose(meta, X, genes, pcs=20):
    rows, summaries, gene_rows = [], [], []
    for lab in sorted(meta.lab.unique()):
        test = meta.lab.eq(lab).to_numpy(); train = ~test
        if train.sum() < 3 or test.sum() < 1: continue
        A, B = X[train], X[test]
        mu, sd = A.mean(0), A.std(0)
        active = sd > 1e-12
        if not active.any(): raise ValueError('No variable training genes')
        Z = (A[:,active]-mu[active])/sd[active]; Q = (B[:,active]-mu[active])/sd[active]
        pca = PCA(n_components=min(pcs,len(A)-1,Z.shape[1]), svd_solver='randomized', random_state=0)
        P = pca.fit_transform(Z); R = pca.transform(Q)
        metrics = {'standardized_rms': (Z,Q,lambda a,b: euclidean_distances(a,b)/np.sqrt(Z.shape[1])), 'pca': (P,R,euclidean_distances), 'cosine':(Z,Q,cosine_distances)}
        local = meta.loc[test].copy().reset_index(drop=True)
        summary = dict(lab=lab,n_train=int(train.sum()),n_test=int(test.sum()),n_genes=X.shape[1],n_variable_genes=int(active.sum()),pca_variance_explained=float(pca.explained_variance_ratio_.sum()))
        for name,(a,b,fn) in metrics.items():
            d = nearest(b,a,fn); ref = nearest(a,a,fn,True)
            med = np.median(ref); threshold=np.quantile(ref,.95)
            local[name+'_distance']=d
            summary.update({name+'_test_median':np.median(d),name+'_train_loo_median':med,name+'_median_ratio':np.median(d)/med if med>0 else np.nan,name+'_fraction_above_train_p95':np.mean(d>threshold)})
        lo,hi=A.min(0),A.max(0); tol=1e-10*np.maximum(1,np.maximum(abs(lo),abs(hi)))
        outside=(B<lo-tol)|(B>hi+tol)
        local['out_of_range_genes']=outside.sum(1); local['out_of_range_fraction']=outside.mean(1)
        summary.update(fraction_experiments_out_of_range=np.mean(outside.any(1)),fraction_gene_values_out_of_range=outside.mean(),median_out_of_range_genes=np.median(outside.sum(1)))
        for j in np.flatnonzero(outside.any(0)):
            gene_rows.append(dict(lab=lab,gene=genes[j],train_min=lo[j],train_max=hi[j],test_min=B[:,j].min(),test_max=B[:,j].max(),fraction_outside=outside[:,j].mean()))
        y=meta.loc[test,'growth'].to_numpy(); t=meta.loc[train,'growth'].to_numpy()
        summary.update(growth_test_mean=y.mean(),growth_train_mean=t.mean(),growth_mean_shift=y.mean()-t.mean(),growth_test_median=np.median(y),growth_train_median=np.median(t),growth_test_sd=y.std(ddof=1) if len(y)>1 else np.nan,growth_train_sd=t.std(ddof=1),growth_test_min=y.min(),growth_test_max=y.max(),growth_train_min=t.min(),growth_train_max=t.max(),growth_wasserstein=wasserstein_distance(y,t),growth_ks=ks_2samp(y,t).statistic,growth_fraction_outside_train_range=np.mean((y<t.min())|(y>t.max())))
        rows.append(local); summaries.append(summary)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(summaries),pd.DataFrame(gene_rows,columns=['lab','gene','train_min','train_max','test_min','test_max','fraction_outside'])


def plot(meta, summary, out):
    labels=summary.lab.tolist(); short=[x if len(x)<=38 else x[:35]+'...' for x in labels]; pos=np.arange(len(labels))
    for col,title,filename,ref in [('standardized_rms_median_ratio','Median nearest-training distance / training leave-one-out median','distance_distribution.png',1),('fraction_gene_values_out_of_range','Fraction of gene measurements outside training ranges','out_of_range_distribution.png',None),('growth_wasserstein','Growth distribution shift (Wasserstein distance, 1/h)','growth_shift.png',None)]:
        fig,ax=plt.subplots(figsize=(10,max(4,.45*len(labels))))
        ax.barh(pos,summary[col]); ax.set_yticks(pos,short); ax.set_xlabel(title); ax.invert_yaxis()
        if ref is not None: ax.axvline(ref,linestyle='--')
        fig.tight_layout(); fig.savefig(out/filename,dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,max(4,.45*len(labels))))
    ax.boxplot([meta.loc[meta.lab.eq(l),'growth'] for l in labels],vert=False,labels=short); ax.set_xlabel('Growth rate (1/h)'); ax.invert_yaxis(); fig.tight_layout(); fig.savefig(out/'growth_distribution_by_lab.png',dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path); p.add_argument('--out',type=Path,default=Path('results/baumstark_difficulty')); p.add_argument('--pcs',type=int,default=20); args=p.parse_args()
    if args.pcs<1: p.error('--pcs must be positive')
    from splits import load_data
    data=load_data('mg1655',**({'path':args.data} if args.data else {}))
    meta,X=aggregate(data)
    if not meta.lab.str.startswith('Baum').any(): raise ValueError('No Baumstark experiments in MG1655 subset')
    detail,summary,genes=diagnose(meta,X,data.genes,args.pcs)
    args.out.mkdir(parents=True,exist_ok=True)
    detail.to_csv(args.out/'experiment_diagnostics.csv',index=False); summary.to_csv(args.out/'lab_summary.csv',index=False); genes.to_csv(args.out/'out_of_range_by_gene.csv',index=False)
    summary.filter(regex='^lab$|^n_|distance|median_ratio|train_loo|above_train|pca_variance|test_median').to_csv(args.out/'distance_summary.csv',index=False)
    summary[['lab','n_train','n_test','fraction_experiments_out_of_range','fraction_gene_values_out_of_range','median_out_of_range_genes']].to_csv(args.out/'out_of_range_summary.csv',index=False)
    summary.filter(regex='^lab$|^n_train$|^n_test$|^growth_').to_csv(args.out/'growth_shift_by_lab.csv',index=False)
    plot(meta,summary,args.out)
    print(summary[['lab','n_test','standardized_rms_median_ratio','fraction_gene_values_out_of_range','growth_wasserstein']].to_string(index=False)); print('Saved:',args.out)

if __name__=='__main__': main()

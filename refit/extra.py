import sys, numpy as np, pandas as pd
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model import load, BilinearALS, metrics
from sklearn.model_selection import GroupKFold
P = os.path.abspath(sys.argv[1])  # path to Merged_Data_5.csv
# 1) within-study correlation under study holdout
for tag in ['all','mg1655']:
    d,X,Y,y=load(P, tag=='mg1655'); o=pd.read_csv(os.path.join(HERE, f'oof_{tag}.csv'))
    s=d['GEO.accession'].astype(str).values
    for col in ['study|Ran bilinear, k=1 (ALS)','study|genes only (ridge)']:
        rs=[];ws=[]
        for g in np.unique(s):
            m=s==g
            if m.sum()>=8 and np.std(y[m])>0:
                rs.append(np.corrcoef(y[m],o[col].values[m])[0,1]); ws.append(m.sum())
        print(tag,col,'within-study r (weighted, studies>=8 rows):',round(np.average(rs,weights=ws),3),'n studies',len(rs))
# 2) Ran-style rarity weights vs none, fixed lambdas, experiment holdout, MG1655
d,X,Y,y=load(P,True); g=d['Experiment'].values
vals,cnt=np.unique(y,return_counts=True); dens=dict(zip(vals,cnt))
from scipy.stats import gaussian_kde
kde=gaussian_kde(np.log(y)); w=1/kde(np.log(y)); w=w/w.mean()
class W(BilinearALS):
    def fit(self,X,Y,y,sw):
        r=np.sqrt(sw); self._sw=r
        return super().fit(X,Y,y)  # placeholder
def fit_weighted(Xtr,Ytr,ytr,sw,k,lg,le):
    # weighted ALS via row scaling of the residual: implement by duplicating logic
    m=BilinearALS(k=k,lam_g=lg,lam_e=le)
    m.mu,m.sd=Xtr.mean(0),Xtr.std(0)+1e-8
    Xa=m._prep_x(Xtr); Ya=np.hstack([Ytr,np.ones((len(Ytr),1))])
    t=np.log(ytr); m.t_mean=np.average(t,weights=sw); t=t-m.t_mean
    n=len(t); rng=np.random.default_rng(0); E=rng.normal(size=(k,Ya.shape[1])); E/=np.linalg.norm(E,axis=1,keepdims=True)
    Kx=Xa@Xa.T; Wd=np.diag(sw)
    for _ in range(50):
        A=Ya@E.T; K=Kx*(A@A.T)
        alpha=np.linalg.solve(K@Wd+lg*np.eye(n), t)          # weighted dual ridge
        alpha=sw*alpha
        G=(A*alpha[:,None]).T@Xa
        B=Xa@G.T; F=(B[:,:,None]*Ya[:,None,:]).reshape(n,-1)
        e=np.linalg.solve(F.T@(F*sw[:,None])+le*np.eye(F.shape[1]),F.T@(sw*t)); E=e.reshape(k,-1)
        s_=np.linalg.norm(E,axis=1,keepdims=True)+1e-12; E,G=E/s_,G*s_
    m.G,m.E=G,E; return m
for name,sw_all in [('unweighted',np.ones_like(y)),('rarity-weighted',w)]:
    oof=np.zeros_like(y)
    for tr,te in GroupKFold(10).split(X,y,g):
        m=fit_weighted(X[tr],Y[tr],y[tr],sw_all[tr],2,100,1); oof[te]=m.predict(X[te],Y[te])
    ratio=np.maximum(oof,y)/np.minimum(oof,y)
    zone=np.where(y<0.3,'low',np.where(y>0.8,'high','mid'))
    print(name,metrics(y,oof),{z:round(float(np.mean(ratio[zone==z]>1.5)),2) for z in ['low','mid','high']})

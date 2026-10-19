import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#9a9994','axes.labelcolor':'#52514e',
 'xtick.color':'#52514e','ytick.color':'#52514e','axes.spines.top':False,'axes.spines.right':False})
INK='#0b0b0b'; SURF='#fcfcfb'
o=pd.read_csv(os.path.join(HERE, 'oof_all.csv')); y=o.actual.values; p=o['experiment|Ran bilinear, k=1 (ALS)'].values
zone=np.where(y<0.3,'low',np.where(y>0.8,'high','mid'))
fig,ax=plt.subplots(figsize=(6.2,4.6),facecolor=SURF); ax.set_facecolor(SURF)
lim=[0.05,2.0]; xs=np.linspace(*lim,50)
ax.plot(xs,xs,color='#52514e',lw=1); ax.plot(xs,xs*1.5,color='#c3c2b7',lw=1,ls='--'); ax.plot(xs,xs/1.5,color='#c3c2b7',lw=1,ls='--')
for z,c,m,lab in [('low','#eb6834','^','Slow growers (<0.3/h): 90% outliers, all over-predicted'),
                  ('mid','#2a78d6','o','Middle (0.3–0.8/h): 6% outliers'),
                  ('high','#1baf7a','s','Fast growers (>0.8/h): 32% outliers, all under-predicted')]:
    k=zone==z; ax.scatter(y[k],p[k],s=22,c=c,marker=m,edgecolors=SURF,linewidths=0.8,label=lab,zorder=3)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ticks=[0.1,0.2,0.5,1,2]; ax.set_xticks(ticks); ax.set_xticklabels(ticks); ax.set_yticks(ticks); ax.set_yticklabels(ticks)
ax.set_xlabel('Actual growth rate (1/h)'); ax.set_ylabel('Predicted growth rate (1/h)')
ax.text(1.32,1.75,'1.5× band',color='#52514e',fontsize=8)
ax.set_title("Ran's model refit (1 trait), held-out experiments, all 589 samples",color=INK,fontsize=10,loc='left')
ax.legend(loc='lower right',frameon=False,fontsize=7.5,labelcolor='#52514e'); ax.grid(color='#ecebe8',lw=0.6,zorder=0)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_scatter.png'),dpi=200,facecolor=SURF)

r=pd.read_csv(os.path.join(HERE, 'results_all.csv')); order=['environment only (ridge)','genes only (ridge)','genes + environment additive (ridge)',
 'Ran bilinear, k=1 (ALS)','Ran bilinear, k=2 (ALS)','Ran bilinear, k=3 (ALS)']
names=['Environment\nonly','Genes\nonly','Genes +\nenvironment','Ran model\n1 trait','Ran model\n2 traits','Ran model\n3 traits']
fig,ax=plt.subplots(figsize=(6.2,3.9),facecolor=SURF); ax.set_facecolor(SURF)
x=np.arange(len(order)); w=0.36
for i,(split,c,lab) in enumerate([('experiment','#2a78d6','Held-out experiments'),('study','#eb6834','Held-out studies (new labs)')]):
    v=[r[(r.split==split)&(r.model==m)].r.values[0] for m in order]
    b=ax.bar(x+(i-0.5)*w,v,w-0.04,color=c,label=lab,zorder=3)
    for xi,vi in zip(x+(i-0.5)*w,v): ax.text(xi,vi+(0.02 if vi>=0 else -0.07),f'{vi:.2f}',ha='center',fontsize=7,color='#52514e')
ax.axhline(0,color='#9a9994',lw=0.8); ax.axhline(0.81,color='#52514e',lw=0.8,ls=':'); ax.text(-0.45,0.88,'Wytock & Motter 0.81',fontsize=7,color='#52514e',ha='left')
ax.set_xticks(x); ax.set_xticklabels(names,fontsize=8); ax.set_ylabel('Correlation r (pred vs actual)'); ax.set_ylim(-0.5,1.05)
ax.set_title('Every model works on seen labs and fails on new ones (all 589 samples)',color=INK,fontsize=10,loc='left')
ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2,labelcolor='#52514e'); ax.grid(axis='y',color='#ecebe8',lw=0.6,zorder=0)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_bars.png'),dpi=200,facecolor=SURF)

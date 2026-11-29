import numpy as np
import pandas as pd
from types import SimpleNamespace
from followup import measure, matched, within
rng=np.random.default_rng(4)
A=rng.normal(size=(12,5)); B=A[:3]+20
s,d=measure(A,B,3)
assert s['outside_fraction']==1 and s['rms_ratio']>1
X=np.vstack([A,B]); meta=pd.DataFrame({'lab':['other']*12+['Baumstark']*3,'growth':np.arange(15.)})
m=matched(meta,X,3,2,0,2)
assert len(m)==4 and (m.n_train==3).all()
# Grouped repeats: 6 experiments with 2 rows each.
info=pd.DataFrame({'GEO.accession':['Baumstark']*12,'Experiment':np.repeat(np.arange(6),2)})
data=SimpleNamespace(info=info,X=A,y=np.arange(12.))
f,d=within(data,[(np.arange(2,12),np.arange(2)),(np.arange(10),np.arange(10,12))],2)
assert len(d)==2 and (f.n_train==5).all() and (f.n_test==1).all()
try: within(data,[(np.arange(1,12),np.array([0]))],2)
except ValueError as e: assert 'leakage' in str(e)
else: raise AssertionError('Expected leakage check')
print('Follow-up synthetic tests passed')

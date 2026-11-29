import numpy as np
import pandas as pd
from coverage_error import join, METRICS
c=pd.DataFrame({'experiment':[1,2,3,4],'fold':[0,0,1,1],'growth':[.1,.2,.3,.4],'n_repeats':[3]*4,**{k:[1,2,3,4] for k in METRICS}})
p=pd.DataFrame({'experiment':np.repeat(c.experiment,3),'actual':np.repeat(c.growth,3),'row':range(12),'baseline':np.repeat([np.sqrt(.3*.4)]*2+[np.sqrt(.1*.2)]*2,3),'ridge, all genes':[.2]*12})
d=join(c,p); assert len(d)==8; assert np.isclose(d[d.model=='ridge, all genes'].error.mean(),.1)
for bad in [p.assign(baseline=.5),p.iloc[:-1],p.assign(actual=.5)]:
    try: join(c,bad)
    except ValueError: pass
    else: raise AssertionError('Bad input accepted')
print('Synthetic join and validation tests passed')

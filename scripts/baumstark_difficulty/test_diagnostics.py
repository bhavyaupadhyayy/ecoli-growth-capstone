import numpy as np
import pandas as pd
from types import SimpleNamespace
from baumstark_difficulty import aggregate, diagnose

def main():
    d=SimpleNamespace(info=pd.DataFrame({'GEO.accession':['A']*4+['B']*3,'Experiment':['1','1','2','3','1','2','3']}), X=np.array([[0,0],[0,0],[1,1],[2,2],[10,10],[11,11],[12,12]],float),y=np.array([1,1,2,3,4,5,6]))
    meta,X=aggregate(d); assert len(meta)==6; assert meta.n_repeats.iloc[0]==2
    detail,s,genes=diagnose(meta,X,['g1','g2'],2)
    assert len(detail)==6 and len(s)==2
    b=s.loc[s.lab=='B'].iloc[0]; assert b.fraction_gene_values_out_of_range==1; assert np.isclose(b.growth_wasserstein,3); assert b.standardized_rms_median_ratio>1
    assert len(genes)==4
    print('Synthetic diagnostic tests passed')
if __name__=='__main__': main()

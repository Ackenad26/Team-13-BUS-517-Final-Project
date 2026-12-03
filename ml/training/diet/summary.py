import json, glob, numpy as np, pandas as pd, sys; sys.path.insert(0,'src')
from common import T
rows=[]
for f in glob.glob('out/*_r*.json'):
    if 'lr_log' in f: continue
    J=json.load(open(f))
    for t,r in J['targets'].items(): rows.append(dict(model=J['model'],round=J['round'],target=t,**{k:r[k] for k in ('test_cost_per_1000','answered','acc_answered','false_safe','false_notsafe','unknown','n_test','t_safe','t_notsafe')}))
D=pd.DataFrame(rows)
print(D.groupby('model').round.nunique())
P=D.pivot_table(index='target',columns='model',values='test_cost_per_1000',aggfunc='mean').reindex(T)
P.loc['AVERAGE']=P.mean(); print(P.round(1))
S=D.groupby(['model','round']).test_cost_per_1000.mean().groupby('model').agg(['mean','std']); print(S.round(2))
A=D.groupby('model')[['answered','acc_answered']].mean(); print(A.round(4))
FS=D.groupby('model')[['false_safe','false_notsafe','unknown','n_test']].sum(); FS['fs_per_1000']=1000*FS.false_safe/FS.n_test; print(FS)
D.to_csv('out/all_results.csv',index=False)

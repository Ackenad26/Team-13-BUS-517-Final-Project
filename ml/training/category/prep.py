import sys; sys.path.insert(0,'src')
from common import *
d=load(); kn=d[d.label.notna()].reset_index(drop=True)
kn['fold']=folds(kn)
kn[['code','fold']].to_parquet('data/folds.parquet')
print(kn.groupby('fold').agg(n=('code','size'),groups=('group','nunique')))
# leakage check: no group in two folds
print('groups in >1 fold:',(kn.groupby('group').fold.nunique()>1).sum())

import sys; sys.path.insert(0,'src')
from common import *
d=load(); kn=d[d.yuka_score.notna()].reset_index(drop=True)
kn['fold']=folds(kn); kn[['code','fold']].to_parquet('data/folds.parquet')
print(kn.groupby('fold').agg(n=('code','size'),brands=('group','nunique'),mean=('yuka_score','mean')))

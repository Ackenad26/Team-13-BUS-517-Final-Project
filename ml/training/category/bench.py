import sys,time; sys.path.insert(0,'src')
from common import *
from sklearn.feature_selection import chi2, SelectKBest
import lightgbm as lgb
d=load(); kn=d[d.label.notna()].reset_index(drop=True); del d
kn=kn.merge(pd.read_parquet('data/folds.parquet'),on='code')
tr=kn[kn.fold>=2]
y=pd.factorize(tr.label)[0]
fz=Featurizer().fit(tr); T=fz.text(tr)
sel=SelectKBest(chi2,k=3000).fit(T,y); X=sp.hstack([sel.transform(T),sp.csr_matrix(np.nan_to_num(fz.nut_raw(tr),nan=-1))]).tocsr().astype(np.float32)
for nl in [31]:
    t=time.time(); m=lgb.LGBMClassifier(objective='multiclass',n_estimators=5,learning_rate=0.15,num_leaves=nl,max_bin=31,min_child_samples=20,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,n_jobs=2,verbose=-1).fit(X,y)
    print('5 iters',time.time()-t,flush=True)

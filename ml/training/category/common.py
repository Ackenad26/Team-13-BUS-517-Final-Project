import pandas as pd, numpy as np, scipy.sparse as sp, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
NUT=['energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']
CAPS={'energy-kcal_100g':900}
def load():
    d=pd.read_parquet('data/model.parquet')
    d['name_txt']=(d.product_name.fillna('')+' '+d.generic_name.fillna('')).str.lower()
    d['ing_txt']=d.ingredients_text.fillna('').str.lower()
    return d
def nut_matrix(d):
    X=d[NUT].astype(float).values.copy()
    for j,c in enumerate(NUT):
        cap=CAPS.get(c,100); bad=(X[:,j]<0)|(X[:,j]>cap); X[bad,j]=np.nan
    miss=np.isnan(X).astype(np.float32)
    return X, miss
def folds(known, k=5, seed=42):
    sgkf=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed)
    f=np.full(len(known),-1)
    for i,(_,te) in enumerate(sgkf.split(np.zeros(len(known)),known.label.values,known.group.values)): f[te]=i
    return f
class Featurizer:
    """Fit ONLY on training rows; then transform val/test/unlabeled."""
    def __init__(self, max_name=40000, max_ing=40000):
        self.vn=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=max_name,sublinear_tf=True,token_pattern=r'(?u)\b[a-z][a-z]+\b')
        self.vi=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=max_ing,sublinear_tf=True,token_pattern=r'(?u)\b[a-z][a-z]+\b')
    def fit(self,d):
        self.vn.fit(d.name_txt); self.vi.fit(d.ing_txt)
        X,_=nut_matrix(d); Xl=np.log1p(X)
        self.med=np.nanmedian(Xl,0); self.mu=np.nanmean(Xl,0); self.sd=np.nanstd(Xl,0)+1e-6
        return self
    def text(self,d):
        return sp.hstack([self.vn.transform(d.name_txt),self.vi.transform(d.ing_txt)]).tocsr().astype(np.float32)
    def nut_scaled(self,d):
        X,m=nut_matrix(d); Xl=np.log1p(X); Xl=np.where(np.isnan(Xl),self.med,Xl)
        return np.hstack([(Xl-self.mu)/self.sd,m]).astype(np.float32)
    def nut_raw(self,d):
        X,m=nut_matrix(d); return X.astype(np.float32)
    def names(self):
        return ['name:'+t for t in self.vn.get_feature_names_out()]+['ing:'+t for t in self.vi.get_feature_names_out()]

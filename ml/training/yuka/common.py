import pandas as pd, numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
NUT=['energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']
EXTRA=['nutriscore_score','nova_group']
MASKCOLS=NUT+EXTRA
CAPS={'energy-kcal_100g':900}
def bands(y): return np.digitize(y,[25,50,75])
def load():
    d=pd.read_parquet('data/all.parquet')
    d['name_txt']=(d.product_name.fillna('')+' '+d.generic_name.fillna('')).str.lower()
    d['ing_txt']=d.ingredients_text.fillna('').str.lower()
    d['organic']=d.labels_tags.fillna('').str.contains('organic').astype(np.float32)
    d['ing_len']=np.log1p(d.ing_txt.str.len()); d['ing_n']=np.log1p(d.ing_txt.str.count(','))
    d['fg']=d.food_group.fillna('unknown')
    return d
def miss_patterns(un):
    """Missingness patterns (which nutrient fields are blank) of the products that lack a score. No labels used."""
    return un[MASKCOLS].isna().values
def apply_mask(d, pats, rng):
    d=d.copy(); P=pats[rng.integers(0,len(pats),len(d))]
    for j,c in enumerate(MASKCOLS): d.loc[P[:,j],c]=np.nan
    d['masked']=1.0
    return d
def folds(kn,k=5,seed=42):
    f=np.full(len(kn),-1)
    for i,(_,te) in enumerate(StratifiedGroupKFold(k,shuffle=True,random_state=seed).split(np.zeros(len(kn)),bands(kn.yuka_score.values),kn.group.values)): f[te]=i
    return f
def num_raw(d):
    X=d[NUT].astype(float).values.copy()
    for j,c in enumerate(NUT):
        bad=(X[:,j]<0)|(X[:,j]>CAPS.get(c,100)); X[bad,j]=np.nan
    E=d[EXTRA].astype(float).values
    return np.hstack([X,E,d[['organic','ing_len','ing_n']].values]).astype(np.float64)
class Featurizer:
    """Fit ONLY on training rows; transform val/test/unlabeled."""
    def __init__(self,max_name=30000,max_ing=30000):
        tp=r'(?u)\b[a-z][a-z0-9]+\b'
        self.vn=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=max_name,sublinear_tf=True,token_pattern=tp,dtype=np.float32)
        self.vi=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=max_ing,sublinear_tf=True,token_pattern=tp,dtype=np.float32)
    def fit(self,d):
        self.vn.fit(d.name_txt); self.vi.fit(d.ing_txt)
        self.fgs=sorted(d.fg.unique())
        X=num_raw(d); X[:,:8]=np.log1p(X[:,:8])
        self.med=np.nanmedian(X,0); self.mu=np.nanmean(X,0); self.sd=np.nanstd(X,0)+1e-6
        return self
    def fg(self,d):
        idx=pd.Categorical(d.fg,categories=self.fgs).codes
        r=np.where(idx>=0)[0]
        return sp.csr_matrix((np.ones(len(r),np.float32),(r,idx[r])),shape=(len(d),len(self.fgs)))
    def text(self,d): return sp.hstack([self.vn.transform(d.name_txt),self.vi.transform(d.ing_txt)]).tocsr()
    def dense_scaled(self,d):
        X=num_raw(d); m=np.isnan(X[:,:10]).astype(np.float32); X[:,:8]=np.log1p(X[:,:8])
        X=np.where(np.isnan(X),self.med,X)
        return np.hstack([(X-self.mu)/self.sd,m]).astype(np.float32)
    def linear(self,d,T=None):
        T=self.text(d) if T is None else T
        return sp.hstack([T,self.fg(d),sp.csr_matrix(self.dense_scaled(d))]).tocsr()
    def tree(self,d,sel,T=None):
        T=self.text(d) if T is None else T
        return sp.hstack([sel.transform(T),self.fg(d),sp.csr_matrix(np.nan_to_num(num_raw(d),nan=-1))]).tocsr().astype(np.float32)

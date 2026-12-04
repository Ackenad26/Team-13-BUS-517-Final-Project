"""Shared featurization for the store-page models. Training side (sklearn) + export of everything
the pure-Python runtime (ml/live_model.py) needs to reproduce it exactly."""
import re, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
NUT = ['energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']
CAPS = {'energy-kcal_100g': 900}
TP = r'(?u)\b[a-z][a-z]+\b'
HINTS=[(r'worcestershire|caesar|fish sauce|nam pla|anchov|bonito|dashi|surimi|kimchi|whitefish|\bpike\b|omega[- ]?3',' h_fish'),
 (r'oyster sauce|kimchi|shrimp paste|prawn|surimi',' h_shellfish'),
 (r'pesto|amaretto|marzipan|frangipane|praline|nougat|gianduja|baklava|bitter almond|almond extract|nut meats?|nutella',' h_treenut'),
 (r'satay|pad thai|groundnut|arachis|mole sauce',' h_peanut'),
 (r'whey|casein|caseinate|lactose|ghee|curds?|paneer|milk solids|milk powder|cream cheese|butter ?milk|lactalbumin|lactitol',' h_milk'),
 (r'mayonnaise|mayo|aioli|meringue|albumen|egg ?white|egg ?yolk|custard|hollandaise|tartare sauce|carbonara',' h_egg'),
 (r'soy sauce|teriyaki|tempura|panko|bread ?crumbs?|rusk|croutons?|seitan|malt vinegar|beer|couscous|bulgur|orzo|udon|ramen|phyllo|filo',' h_wheat'),
 (r'gelatine?|collagen|lard|tallow|bacon|pancetta|prosciutto|chorizo|salami|pepperoni|rennet|bone broth|chicken (stock|broth|fat)|beef (stock|broth|fat)',' h_meat'),
 (r'honey|beeswax|carmine|cochineal|shellac|lanolin|vitamin d3',' h_animal'),
 (r'\bvegan\b|plant[- ]based|dairy[- ]free|non[- ]dairy',' h_plant'),
 (r'may contain|traces? of|made (in|on) (a )?(facility|equipment|line)|produced in a|processed in a|same (equipment|line|machinery|factory)',' h_traces')]
HNAMES = [b.strip() for _, b in HINTS]
HRE = [re.compile(a) for a, _ in HINTS]

def texts(d):
    name = d.product_name.fillna('').str.lower()
    ing = d.ingredients_text.fillna('').str.lower()
    return name, ing

def nut_raw(d):
    X = d[NUT].astype(float).values.copy()
    for j, c in enumerate(NUT):
        bad = (X[:, j] < 0) | (X[:, j] > CAPS.get(c, 100)); X[bad, j] = np.nan
    return X

def hint_matrix(name, ing):
    s = (ing + ' ' + name).values
    H = np.zeros((len(s), len(HRE)), np.float32)
    for j, r in enumerate(HRE):
        H[:, j] = [1.0 if r.search(x) else 0.0 for x in s]
    return H

class Feat:
    def __init__(self, maxf=15000):
        self.vn = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=maxf, sublinear_tf=True, token_pattern=TP, dtype=np.float32)
        self.vi = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=maxf, sublinear_tf=True, token_pattern=TP, dtype=np.float32)
    def fit(self, d):
        n, i = texts(d); self.vn.fit(n); self.vi.fit(i)
        X = np.log1p(nut_raw(d))
        self.med = np.nanmedian(X, 0); self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0) + 1e-6
        return self
    def dense(self, d):
        X = nut_raw(d); m = np.isnan(X).astype(np.float32); X = np.log1p(X)
        X = np.where(np.isnan(X), self.med, X)
        return np.hstack([(X - self.mu) / self.sd, m]).astype(np.float32)
    def transform(self, d, extra=None):
        n, i = texts(d)
        parts = [self.vn.transform(n), self.vi.transform(i), sp.csr_matrix(hint_matrix(n, i)), sp.csr_matrix(self.dense(d))]
        if extra is not None: parts.append(sp.csr_matrix(extra))
        return sp.hstack(parts).tocsr().astype(np.float32)
    def export(self):
        return {'name_vocab': {k: int(v) for k, v in self.vn.vocabulary_.items()}, 'name_idf': self.vn.idf_.tolist(),
                'ing_vocab': {k: int(v) for k, v in self.vi.vocabulary_.items()}, 'ing_idf': self.vi.idf_.tolist(),
                'hints': [[a, b.strip()] for a, b in HINTS], 'nut': NUT, 'caps': CAPS,
                'med': self.med.tolist(), 'mu': self.mu.tolist(), 'sd': self.sd.tolist()}

def folds(d, k=5):
    return (pd.util.hash_array(d.group.values.astype(object)) % k).astype(int)

def mask_like(d, rng, frac=0.25):
    """copies of rows with nutrients blanked the way store pages often are (none, or some)"""
    s = d.sample(frac=frac, random_state=int(rng.integers(1e9))).copy()
    allm = rng.random(len(s)) < 0.6
    for c in NUT:
        drop = allm | (rng.random(len(s)) < 0.2)
        s.loc[drop, c] = np.nan
    return s

import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/tmp/claude-0/-home-user/db030f08-40bc-540c-a3c1-66e17038d0ea/scratchpad/pkg')
from feat import *
from ml.live_model import _Featurizer
d = pd.read_parquet('all.parquet'); kn = d[d.fg_label.notna()].reset_index(drop=True)
fz = Feat().fit(kn); meta = json.load(open('cat_model.json'))
assert fz.export()['name_vocab'] == meta['feat']['name_vocab'], 'vocab differs'
pf = _Featurizer(meta['feat'])
s = kn.sample(500, random_state=3).copy(); s.loc[s.index[::4], NUT] = np.nan
X = fz.transform(s).toarray()
P = np.zeros_like(X)
for i, (_, r) in enumerate(s.iterrows()):
    nut = {c: r[c] for c in NUT if pd.notna(r[c])}
    for j, v in pf.transform(r.product_name if isinstance(r.product_name, str) else '', r.ingredients_text if isinstance(r.ingredients_text, str) else '', nut).items(): P[i, j] = v
print('max |feature diff|', float(np.abs(X - P).max()), 'nnz', int((X != 0).sum()), int((P != 0).sum()))

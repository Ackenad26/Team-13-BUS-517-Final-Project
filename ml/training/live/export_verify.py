"""gzip the trained models into the repo package and check the pure-Python runtime matches sklearn/LightGBM."""
import gzip, shutil, json, sys, time, numpy as np, pandas as pd
PKG = '/tmp/claude-0/-home-user/db030f08-40bc-540c-a3c1-66e17038d0ea/scratchpad/pkg'
OUT = PKG + '/ml/data/live/'
import os; os.makedirs(OUT, exist_ok=True)
which = sys.argv[1:] or ['cat', 'yuka', 'diet']
for m in which:
    for ext in (['.json', '.bin'] if m != 'diet' else ['.json']):
        with open(f'{m}_model{ext}', 'rb') as fi, gzip.open(OUT + f'{m}_model{ext}.gz', 'wb', compresslevel=9) as fo: shutil.copyfileobj(fi, fo)
sys.path.insert(0, PKG)
from feat import *; from common_x import mlp_forward_q
from ml.live_model import _MLP, _Featurizer, _tree, LIVE_DIR
import scipy.sparse as sp
d = pd.read_parquet('all.parquet').sample(300, random_state=1).reset_index(drop=True)
d.loc[::3, NUT] = np.nan
def dict_rows(fz, rows, extra=None):
    out = []
    for i, r in rows.iterrows():
        nut = {c: r[c] for c in NUT if pd.notna(r[c])}
        x = fz.transform(r.product_name if isinstance(r.product_name, str) else '', r.ingredients_text if isinstance(r.ingredients_text, str) else '', nut)
        out.append(x)
    return out
def to_dense(xs, n):
    M = np.zeros((len(xs), n), np.float32)
    for i, x in enumerate(xs):
        for j, v in x.items(): M[i, j] = v
    return M
for m in which:
    t = time.time()
    if m == 'diet':
        meta = json.load(open('diet_model.json')); fz = _Featurizer(meta['feat'])
        import lightgbm as lgb
        # rebuild the training-side features with sklearn objects is not stored; compare trees vs saved raw scores instead
        allp = pd.read_parquet('all.parquet'); allp = allp[allp.ingredients_text.fillna('').str.strip() != ''].reset_index(drop=True)
        for tg in ['vegan', 'dairy', 'gluten', 'peanut']:
            chk = np.load(f'diet_check_{tg}.npy'); idx = chk[:50, 0].astype(int)
            rows = allp.iloc[idx]
            xs = dict_rows(fz, rows)
            from array import array
            xs = [dict(zip(x.keys(), array('f', x.values()))) for x in xs]
            py = np.array([sum(_tree(tr, x) for tr in meta['targets'][tg]['trees']) for x in xs])
            print(m, tg, 'max |raw diff|', float(np.abs(py - chk[:50, 1]).max()))
    else:
        mlp = _MLP(LIVE_DIR + f'/{m}_model'); fz = mlp.feat
        xs = dict_rows(fz, d)
        if m == 'yuka':
            for x in xs: x[fz.n_base + len(mlp.meta['groups'])] = 1.0
        py = np.array([mlp.forward(x) for x in xs])
        X = to_dense(xs, mlp.n_in); ref = mlp_forward_q(X, f'{m}_model')
        print(m, 'max |diff| vs numpy int8 forward', float(np.abs(py - ref).max()), 'secs/row', (time.time() - t) / len(d))

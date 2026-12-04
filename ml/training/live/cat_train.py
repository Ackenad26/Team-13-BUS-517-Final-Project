import sys, json, time, numpy as np, pandas as pd
from feat import *; from common_x import *
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
FP, FN = 0.47, 0.05
d = pd.read_parquet('all.parquet'); kn = d[d.fg_label.notna()].reset_index(drop=True)
f = folds(kn); le = LabelEncoder().fit(kn.fg_label); y = le.transform(kn.fg_label); C = len(le.classes_)
def fit(rows, ep=2):
    fz = Feat().fit(kn[rows]); X = fz.transform(kn[rows])
    m = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-4, batch_size=256, learning_rate_init=1e-3, random_state=0)
    yy = y[rows]
    for e in range(ep):
        idx = np.random.RandomState(e).permutation(X.shape[0])
        for i in range(0, len(idx), 20000): m.partial_fit(X[idx[i:i+20000]], yy[idx[i:i+20000]], classes=np.arange(C))
        print('epoch', e, flush=True)
    return fz, m
def cost(P, yt, t):
    conf = P.max(1); pred = P.argmax(1); ans = conf >= t
    return np.where(ans, np.where(pred == yt, 0, FP), FN).mean() * 1000, ans.mean(), (pred == yt)[ans].mean(), (pred == yt).mean()
t0 = time.time()
tr, va, te = (f >= 2), f == 1, f == 0
fz, m = fit(tr)
Pv = m.predict_proba(fz.transform(kn[va])); Pt = m.predict_proba(fz.transform(kn[te]))
ts = np.linspace(0.5, 0.995, 100); cv = [cost(Pv, y[va], t)[0] for t in ts]; t = float(ts[int(np.argmin(cv))])
c, a, acc_a, acc = cost(Pt, y[te], t)
# also: test with nutrients removed (store pages without a nutrition panel)
te_nonut = kn[te].copy(); te_nonut[NUT] = np.nan
c2, a2, acc_a2, acc2 = cost(m.predict_proba(fz.transform(te_nonut)), y[te], t)
res = dict(threshold=t, test_cost_per_1000=c, answered=a, acc_answered=acc_a, acc_all=acc,
           no_nutrition=dict(cost_per_1000=c2, answered=a2, acc_answered=acc_a2), secs=time.time() - t0)
print(res, flush=True); json.dump(res, open('cat_eval.json', 'w'), indent=1)
# final: all labelled rows
fz, m = fit(np.ones(len(kn), bool))
meta = dict(feat=fz.export(), classes=le.classes_.tolist(), threshold=t, kind='classifier')
save_mlp('cat_model', m, meta)
print('done', time.time() - t0, flush=True)

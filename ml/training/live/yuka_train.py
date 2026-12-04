import sys, json, time, numpy as np, pandas as pd
from feat import *; from common_x import *
from sklearn.neural_network import MLPRegressor
OVER, UNDER, BETTER, WORSE, UNK = 0.01, 0.003, 0.74, 0.56, 0.15
def bands(v): return np.digitize(v, [25, 50, 75])
def cost(q, y):
    dq = q - y; bq, by = bands(q), bands(y)
    return np.where(dq > 0, OVER * dq, -UNDER * dq) + BETTER * np.maximum(bq - by, 0) + WORSE * np.maximum(by - bq, 0)
d = pd.read_parquet('all.parquet'); kn = d[d.yuka_score.notna()].reset_index(drop=True)
GROUPS = sorted(d.fg_label.dropna().unique().tolist())
def fg_onehot(x):
    M = np.zeros((len(x), len(GROUPS) + 1), np.float32); idx = {g: i for i, g in enumerate(GROUPS)}
    for r, g in enumerate(x.fg_label.values): M[r, idx.get(g, len(GROUPS))] = 1
    return M
def nmiss(x): return x[NUT].isna().sum(1).values
def bucket(miss, p): return np.minimum(miss, 8) // 4 * 4 + bands(p)   # miss 0-3 / 4-7 / 8 x 4 bands
f = folds(kn); rng = np.random.default_rng(0)
def fit(rows, ep=4):
    base = kn[rows]; tr = pd.concat([base, mask_like(base, rng)], ignore_index=True)
    fz = Feat().fit(base); X = fz.transform(tr, fg_onehot(tr)); yy = tr.yuka_score.values / 100
    m = MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-4, batch_size=256, learning_rate_init=1e-3, random_state=0)
    for e in range(ep):
        idx = np.random.RandomState(e).permutation(X.shape[0])
        for i in range(0, len(idx), 20000): m.partial_fit(X[idx[i:i+20000]], yy[idx[i:i+20000]])
        print('epoch', e, flush=True)
    return fz, m
def pred(fz, m, x): return np.clip(100 * m.predict(fz.transform(x, fg_onehot(x))), 0, 100)
t0 = time.time(); tr, va, te = f >= 2, f == 1, f == 0
fz, m = fit(tr)
vx = kn[va]; vxm = vx.copy(); vxm[NUT] = np.nan
P = np.r_[pred(fz, m, vx), pred(fz, m, vxm)]; Y = np.r_[vx.yuka_score.values, vx.yuka_score.values]; MISS = np.r_[nmiss(vx), nmiss(vxm)]
B = bucket(MISS, P); c = cost(np.round(P), Y)
answer = {int(b): bool(c[B == b].mean() < UNK) for b in np.unique(B)}
def evaluate(x):
    p = pred(fz, m, x); b = bucket(nmiss(x), p); ans = np.array([answer.get(int(k), False) for k in b])
    cc = np.where(ans, cost(np.round(p), x.yuka_score.values), UNK)
    return dict(cost_per_1000=float(cc.mean() * 1000), answered=float(ans.mean()), mae_answered=float(np.abs(np.round(p) - x.yuka_score.values)[ans].mean()))
tx = kn[te]; txm = tx.copy(); txm[NUT] = np.nan
res = dict(answer_by_bucket=answer, test=evaluate(tx), test_no_nutrition=evaluate(txm), secs=time.time() - t0)
print(res, flush=True); json.dump(res, open('yuka_eval.json', 'w'), indent=1)
fz, m = fit(np.ones(len(kn), bool))
save_mlp('yuka_model', m, dict(feat=fz.export(), groups=GROUPS, answer_by_bucket={str(k): v for k, v in answer.items()}, kind='regressor',
                               costs=dict(over=OVER, under=UNDER, better=BETTER, worse=WORSE, unknown=UNK)))
print('done', time.time() - t0, flush=True)

import json, time, numpy as np, pandas as pd, lightgbm as lgb
from feat import *; from live_rules import *
C_UNK, C_FNS = 0.60, 1.80
def c_fs(t): return 24.0 if t in ALLERGY else 12.0
def cost(y, dec, t): return np.where(dec == -1, C_UNK, np.where((dec == 1) & (y == 0), c_fs(t), np.where((dec == 0) & (y == 1), C_FNS, 0.0)))
t0 = time.time()
d = pd.read_parquet('all.parquet').merge(pd.read_parquet('warn.parquet'), on='code', how='left'); d = d[d.ingredients_text.fillna('').str.strip() != ''].reset_index(drop=True)
# the allergen statement a store page shows ("Contains: Milk. May contain peanuts.") = Open Food Facts allergens + traces
tagw = lambda s: ' '.join(t.split(':', 1)[-1].replace('-', ' ') for t in str(s).split(',') if t and s == s)
warns = [('contains ' + tagw(a) if a == a and a else '') + (' may contain ' + tagw(t) if t == t and t else '') for a, t in zip(d.allergens.values, d.traces_tags.values)]
f = folds(d); tr, va, te = f >= 2, f == 1, f == 0
fz = Feat().fit(d[tr]); X = fz.transform(d)
names = d.product_name.fillna('').values; ings = [clean(s) for s in d.ingredients_text.fillna('').values]
hits_ing = [set(allergen_hits(s)) for s in ings]
hits = [h | set(allergen_hits(w)) for h, w in zip(hits_ing, warns)]
forced = {t: np.full(len(d), -1) for t in T}
for i in range(len(d)):
    for k in hits[i]:
        forced[k][i] = 0
        for dt in ALLERGEN_DIETS.get(k, []): forced[dt][i] = 0
    for k, v in hard_rules(names[i], ings[i]).items(): forced[k][i] = v
forced_nw = {t: np.full(len(d), -1) for t in T}
for i in range(len(d)):
    for k in hits_ing[i]:
        forced_nw[k][i] = 0
        for dt in ALLERGEN_DIETS.get(k, []): forced_nw[dt][i] = 0
    for k, v in hard_rules(names[i], ings[i]).items(): forced_nw[k][i] = v
anim = [animal_words(names[i], ings[i]) for i in range(len(d))]
print('features', X.shape, 'secs', round(time.time() - t0), flush=True)
def decide(p, ts, tn, t, rows, fset=None):
    dec = np.where(p >= ts, 1, np.where(p <= tn, 0, -1))
    if t in DIET:
        a = np.array([anim[i][t] for i in rows]); dec = np.where((dec == 0) & ~a, -1, dec)
    fr = (fset or forced)[t][rows]; return np.where(fr >= 0, fr, dec)

res = {}
for t in T:
    y = d['y_' + t].values; kn = ~np.isnan(y)
    iva, ite = np.where(va & kn)[0], np.where(te & kn)[0]
    b = lgb.Booster(model_file=f'diet_{t}.lgb')
    pv, pt = b.predict(X[iva]), b.predict(X[ite])
    best = None
    for ts in np.r_[np.linspace(0.5, 0.99, 50), np.linspace(0.99, 0.9999, 40)]:
        for tn in np.linspace(0.0, 0.6, 61):
            if tn >= ts: continue
            c = cost(y[iva], decide(pv, ts, tn, t, iva, forced_nw), t).mean()
            if best is None or c < best[0]: best = (c, ts, tn)
    _, ts, tn = best
    dt = decide(pt, ts, tn, t, ite, forced_nw)
    res[t] = dict(t_safe=float(ts), t_notsafe=float(tn), test_cost_per_1000=float(cost(y[ite], dt, t).mean() * 1000),
                  answered=float((dt != -1).mean()), false_safe=int(((dt == 1) & (y[ite] == 0)).sum()))
    print(t, res[t], flush=True)
json.dump(res, open('diet_eval_no_statement.json', 'w'), indent=1)

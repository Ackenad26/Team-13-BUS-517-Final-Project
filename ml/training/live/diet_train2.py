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
res, models = {}, {}
rng = np.random.default_rng(0)
for t in T:
    y = d['y_' + t].values; kn = ~np.isnan(y)
    itr = np.where(tr & kn)[0]
    if len(itr) > 200000: itr = np.sort(rng.choice(itr, 200000, replace=False))
    iva, ite = np.where(va & kn)[0], np.where(te & kn)[0]
    w = np.where(y[itr] == 0, 4.0, 1.0)
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.1, num_leaves=31, min_child_samples=20, colsample_bytree=0.3,
                           subsample=0.8, subsample_freq=1, reg_lambda=1.0, n_jobs=2, verbose=-1, random_state=0)
    m.fit(X[itr], y[itr].astype(int), sample_weight=w, eval_set=[(X[iva], y[iva].astype(int))], callbacks=[lgb.early_stopping(30, verbose=False)])
    pv, pt = m.predict_proba(X[iva])[:, 1], m.predict_proba(X[ite])[:, 1]
    best = None
    for ts in np.r_[np.linspace(0.5, 0.99, 50), np.linspace(0.99, 0.9999, 40)]:
        for tn in np.linspace(0.0, 0.6, 61):
            if tn >= ts: continue
            c = cost(y[iva], decide(pv, ts, tn, t, iva), t).mean()
            if best is None or c < best[0]: best = (c, ts, tn)
    _, ts, tn = best
    dt = decide(pt, ts, tn, t, ite); ct = cost(y[ite], dt, t); ans = dt != -1
    # no-ingredients case: only the hard rules answer (everything else is "check the label")
    res[t] = dict(t_safe=float(ts), t_notsafe=float(tn), iters=int(m.best_iteration_ or m.n_estimators), test_cost_per_1000=float(ct.mean() * 1000),
                  answered=float(ans.mean()), acc_answered=float((dt[ans] == y[ite][ans]).mean()),
                  false_safe=int(((dt == 1) & (y[ite] == 0)).sum()), n_test=int(len(ite)))
    dn = decide(pt, ts, tn, t, ite, forced_nw)
    res[t]['no_allergen_statement'] = dict(test_cost_per_1000=float(cost(y[ite], dn, t).mean() * 1000), false_safe=int(((dn == 1) & (y[ite] == 0)).sum()))
    m.booster_.save_model(f'diet_{t}.lgb', num_iteration=m.best_iteration_)
    print(t, res[t], round(time.time() - t0), flush=True)
    models[t] = dict(t_safe=float(ts), t_notsafe=float(tn), trees=m.booster_.dump_model(num_iteration=m.best_iteration_)['tree_info'])
    # check: pure python tree eval later; keep a few test preds
    np.save(f'diet_check_{t}.npy', np.c_[ite[:200], m.booster_.predict(X[ite[:200]], raw_score=True, num_iteration=m.best_iteration_)])
json.dump(res, open('diet_eval.json', 'w'), indent=1)
def compact(node):
    if 'leaf_value' in node: return node['leaf_value']
    return [node['split_feature'], node['threshold'], 1 if node['default_left'] else 0, node['missing_type'], compact(node['left_child']), compact(node['right_child'])]
out = dict(feat=fz.export(), targets={t: dict(t_safe=v['t_safe'], t_notsafe=v['t_notsafe'], trees=[compact(x['tree_structure']) for x in v['trees']]) for t, v in models.items()})
json.dump(out, open('diet_model.json', 'w'), separators=(',', ':'))
print('done', round(time.time() - t0), flush=True)

import sys, time, json, os, copy; sys.path.insert(0,'src')
from common import *
from sklearn.feature_selection import f_regression, SelectKBest
model, rnd = sys.argv[1], int(sys.argv[2]); K=5
d=load(); kn=d[d.yuka_score.notna()].reset_index(drop=True); pats=miss_patterns(d[d.yuka_score.isna()]); del d
kn=kn.merge(pd.read_parquet('data/folds.parquet'),on='code'); kn['masked']=0.0
te_f=rnd; va_f=(rnd+1)%K
tr=kn[(kn.fold!=te_f)&(kn.fold!=va_f)]; va=kn[kn.fold==va_f]; te=kn[kn.fold==te_f]
rng=np.random.default_rng(rnd)
# augmentation: 25% of train rows duplicated with nutrient blanks copied from the unscored products' patterns
tr=pd.concat([tr,apply_mask(tr.sample(frac=0.25,random_state=rnd),pats,rng)],ignore_index=True)
vam=apply_mask(va,pats,rng); tem=apply_mask(te,pats,rng)   # "looks like the unscored products" eval copies
sets={'tr':tr,'va':va,'vam':vam,'te':te,'tem':tem}
Y={k:v.yuka_score.values.astype(np.float32) for k,v in sets.items()}
t0=time.time()
fz=Featurizer().fit(tr)   # vocab/idf/medians/scaling from TRAIN rows only
T={k:fz.text(v) for k,v in sets.items()}
log={'model':model,'round':rnd,'n_train':len(tr),'n_val':len(va),'n_test':len(te)}
mae=lambda p,y: float(np.abs(np.clip(p,0,100)-y).mean())
extra={}
if model in ('ridge','mlp'):
    X={k:fz.linear(v,T[k]) for k,v in sets.items()}
    if model=='ridge':
        from sklearn.linear_model import Ridge
        best=None
        for a in [1.0,3.0,10.0]:
            m=Ridge(alpha=a,solver='sag',max_iter=200,tol=1e-3,random_state=0).fit(X['tr'],Y['tr'])
            s=mae(m.predict(X['va']),Y['va']); print('alpha',a,'val MAE',s,flush=True)
            if best is None or s<best[0]: best=(s,a,m)
        m=best[2]; log['params']={'alpha':best[1]}
    else:
        from sklearn.neural_network import MLPRegressor
        m=MLPRegressor(hidden_layer_sizes=(256,),alpha=1e-4,batch_size=256,learning_rate_init=1e-3,random_state=0)
        best=None; bad=0; ytr=Y['tr']/100
        for ep in range(4):
            idx=np.random.RandomState(ep).permutation(X['tr'].shape[0])
            for i in range(0,len(idx),20000): m.partial_fit(X['tr'][idx[i:i+20000]],ytr[idx[i:i+20000]])
            s=mae(100*m.predict(X['va']),Y['va']); print('epoch',ep,'val MAE',s,flush=True)
            if best is None or s<best[0]: best=(s,ep,copy.deepcopy(m)); bad=0
            else:
                bad+=1
                if bad>=1: break
        m=best[2]; log['params']={'hidden':256,'best_epoch':best[1]+1}
        class W:
            def __init__(s,m): s.m=m
            def predict(s,X): return 100*s.m.predict(X)
        m=W(m)
else:
    sel=SelectKBest(f_regression,k=1000).fit(T['tr'],Y['tr'])   # chosen on TRAIN only
    X={k:fz.tree(v,sel,T[k]) for k,v in sets.items()}
    if model!='lgbm': X={k:v.toarray() for k,v in X.items()}   # dense is much faster for sklearn trees
    if model=='tree':
        from sklearn.tree import DecisionTreeRegressor
        best=None
        for depth,leaf in [(20,20),(30,10),(None,30)]:
            m=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,random_state=0).fit(X['tr'],Y['tr'])
            s=mae(m.predict(X['va']),Y['va']); print(depth,leaf,'val MAE',s,flush=True)
            if best is None or s<best[0]: best=(s,(depth,leaf),m)
        m=best[2]; log['params']={'max_depth':best[1][0],'min_samples_leaf':best[1][1]}
    elif model=='rf':
        from sklearn.ensemble import RandomForestRegressor
        m=RandomForestRegressor(n_estimators=40,max_features=0.1,min_samples_leaf=3,max_samples=0.5,n_jobs=4,random_state=0).fit(X['tr'],Y['tr'])
        log['params']={'n_estimators':40,'max_features':0.1,'min_samples_leaf':3,'max_samples':0.5}
        for k in ('va','vam','te','tem'):
            P=np.stack([t.predict(X[k]) for t in m.estimators_]); extra['std_'+k]=P.std(0).astype(np.float32)
    elif model=='lgbm':
        import lightgbm as lgb
        m=lgb.LGBMRegressor(n_estimators=250,learning_rate=0.25,num_leaves=63,max_bin=63,min_child_samples=20,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,reg_lambda=1.0,n_jobs=4,verbose=-1,random_state=0)
        m.fit(X['tr'],Y['tr'],eval_set=[(X['va'],Y['va'])],eval_metric='l1',callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(50)])
        log['params']={'best_iteration':int(m.best_iteration_),'learning_rate':0.25,'num_leaves':63,'max_rounds':250}
pred={k:np.clip(m.predict(X[k]),0,100).astype(np.float32) for k in ('va','vam','te','tem')}
ptr=np.clip(m.predict(X['tr'][:50000]),0,100)
log.update(train_mae=mae(ptr,Y['tr'][:50000]),**{f'{k}_mae':mae(pred[k],Y[k]) for k in pred},
           **{f'{k}_band_acc':float((bands(pred[k])==bands(Y[k])).mean()) for k in pred},secs=time.time()-t0)
print(log,flush=True)
os.makedirs('out',exist_ok=True)
np.savez_compressed(f'out/{model}_r{rnd}.npz',**{'p_'+k:v for k,v in pred.items()},**{'y_'+k:Y[k] for k in pred},**extra,
    code_va=va.code.values,code_te=te.code.values,
    **{'miss_'+k:sets[k][MASKCOLS].isna().sum(1).values.astype(np.int8) for k in pred})
json.dump(log,open(f'out/{model}_r{rnd}.json','w'))
